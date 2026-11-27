"""Artifact-only reports for physical navigation (Experiment 3); no learner import or training."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from rstlib.analysis.plotting import DPI_COMPLEX
from rstlib.core.navigation_storage import (read_json, resolve_artifact,
    atomic_write_json_gz, atomic_write_csv_gz)
from rstlib.core.rnn_navigation import (content_hash, evaluate_navigation,
    planned_training_budget, prospective_power, validate_freeze,
    summarize_development, navigation_config, horizon_log_bounds,
    development_prediction_coverage)


def _read(path):
    return read_json(resolve_artifact(path))


def _gz(path):
    path = Path(path)
    return path if path.suffix == '.gz' else Path(str(path) + '.gz')


def write_json(path, payload):
    atomic_write_json_gz(_gz(path), payload)


def write_csv(path, rows):
    atomic_write_csv_gz(_gz(path), rows)


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _trusted(row):
    return row.get('origin_numerical_resolved', row.get('numerical_resolved')) is True and row.get('optimizer_state_complete') is True


def planning_report(cfg, budget):
    nav = cfg['navigation']
    options = []
    for kappa, eta in ((3, 5), (3, 7), (3, 9), (5, 7)):
        row = planned_training_budget(kappa * eta, nav['development_seeds'],
            nav['validation_seeds'], budget['origin_optimizer_updates'],
            nav['response_updates'], len(budget['response_branches']))
        options.append(dict(grid=f'{kappa} x {eta}', **row))
    response_options = []
    count = budget['n_candidates']
    for m in sorted({min(count, x) for x in (3, 5, 10, count)}):
        row = planned_training_budget(count, nav['development_seeds'], nav['validation_seeds'],
            budget['origin_optimizer_updates'], nav['response_updates'], len(budget['response_branches']),
            validation_response_candidate_count=m)
        pilot = count * row['updates_per_seed_candidate']
        response_options.append(dict(probed_candidates=m, pilot_updates=pilot,
            total_including_pilot=row['total_updates']+pilot, **row))
    missingness_scenarios = []
    # Illustrations only. The actual freeze requires explicit reviewed assumptions.
    for planned in sorted({nav['validation_seeds'], 24, 32, 44}):
        for unknown_fraction in (0., .05, .1, .2):
            resolved_accuracy = .9
            net_accuracy = resolved_accuracy * (1-unknown_fraction)
            power = prospective_power(planned=planned, null_accuracy=.5, alpha=nav['alpha'],
                                      true_accuracies=[net_accuracy])
            missingness_scenarios.append(dict(planned_seeds=planned,
                resolved_accuracy_each_class=resolved_accuracy, unknown_fraction_each_class=unknown_fraction,
                net_accuracy_each_class=net_accuracy, expected_unknowns_each_class=planned*unknown_fraction,
                critical_successes_each_class=power['critical_successes'],
                joint_power_lower_bound=power['joint_power'][0]['intersection_power_bounds'][0],
                scope='Illustrative assumptions; not inferred failure rates or a frozen design.'))
    return dict(grid_alternatives=options, response_subset_scenarios=response_options, selected_budget=budget,
        positive_power=prospective_power(planned=nav['validation_seeds'], null_accuracy=nav['positive_accuracy_threshold'], alpha=nav['alpha']),
        negative_power=prospective_power(planned=nav['validation_seeds'], null_accuracy=nav['negative_accuracy_threshold'], alpha=nav['alpha']),
        missingness_power_scenarios=missingness_scenarios,
        scope='Prospective cost and illustrative power only; freeze requires reviewed conditional accuracies and unknown allowances, response subset and measured pilot timing.')


def _save(fig, path, dpi):
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def _budget_figure(report, path, dpi):
    import matplotlib.pyplot as plt
    rows = report['response_subset_scenarios']
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(rows))
    dev = np.array([r['development_updates'] for r in rows]) / 1e6
    val = np.array([r['validation_updates'] for r in rows]) / 1e6
    pilot = np.array([r['pilot_updates'] for r in rows]) / 1e6
    ax.bar(x, dev, label='Development', color='#336eaa')
    ax.bar(x, val, bottom=dev, label=f"Validation: {rows[0]['validation_seed_count']} seeds", color='#96b8be')
    ax.bar(x, pilot, bottom=dev+val, label='One-seed pilot', color='#aaa39a')
    for i, row in enumerate(rows):
        ax.text(i, dev[i] + val[i] + pilot[i], f"{row['total_including_pilot']/row['exp1_completed_updates']:.2f} × reference", ha='center', va='bottom', fontsize=9)
    ax.axhline(1.761633, ls='--', color='#a45237', lw=1, label='Maintenance-run reference')
    ax.set(xticks=x, xticklabels=[str(r['probed_candidates']) for r in rows], xlabel='Validation controls with all five response branches',
           ylabel='Reserved optimizer updates (millions)', title='Navigation cost: response-subset scenarios')
    ax.set_ylim(0, max(dev + val + pilot) * 1.18)
    ax.legend(frameon=False, fontsize=9)
    fig.text(.5, -.015, 'Forward-only memory, spectral and Lyapunov probes are additional work.', ha='center', fontsize=9)
    fig.tight_layout()
    return _save(fig, path, dpi)


def _bank_figure(records, candidates, path, dpi):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    palette = plt.get_cmap('viridis')
    for candidate in candidates:
        rows = [r for r in records if r['candidate_id'] == candidate['candidate_id']]
        betas = [r['beta'] for r in rows if _trusted(r) and _finite(r.get('beta'))]
        beta = np.mean(betas) if betas else None
        color = palette(np.clip(beta, 0, 1)) if beta is not None else '#bbbbbb'
        axes[0].scatter(candidate['kappa_act'], candidate['eta_G'], color=color, s=85)
        axes[0].annotate(f'{len(betas)}/{len(rows)}', (candidate['kappa_act'], candidate['eta_G']),
                         xytext=(0, 7), textcoords='offset points', ha='center', fontsize=7)
    for row in records:
        beta, information = (row.get('beta'), row.get('information')) if _trusted(row) else (None, None)
        color = palette(np.clip(beta, 0, 1)) if _finite(beta) else '#bbbbbb'
        if _finite(information) and information > 0:
            horizon = row.get('horizon') or {}
            low, high = horizon.get('lower'), horizon.get('upper')
            low = math.log(low) if _finite(low) and low > 0 else None
            high = math.log(high) if _finite(high) and high > 0 else None
            stability = 1 / information
            if low is not None and high is not None:
                axes[1].plot([low, high], [stability, stability], color=color, alpha=.25, lw=1.2)
            elif low is not None:
                axes[1].scatter(low, stability, marker='>', color=color, alpha=.4, s=15)
            elif high is not None:
                axes[1].scatter(high, stability, marker='<', color=color, alpha=.4, s=15)
        gain = row.get('gain_norm')
        if gain is None and all(_finite(row.get(k)) for k in ('gain_kappa', 'gain_eta')):
            gain = math.hypot(row['gain_kappa'], row['gain_eta'])
        if row.get('response_numerical_resolved', row.get('numerical_resolved')) is not True:
            gain = None
        if _finite(beta) and _finite(gain):
            axes[2].scatter(beta, gain, color=color, alpha=.35, s=12)
    axes[0].set(xscale='log', yscale='log', xlabel=r'$\kappa_{\rm act}$', ylabel=r'$\eta_G$')
    axes[0].set_title('Control chart\n(resolved β / planned seeds)', fontsize=11)
    from matplotlib.ticker import NullFormatter
    for axis, field in ((axes[0].xaxis, 'kappa_act'), (axes[0].yaxis, 'eta_G')):
        values = sorted({c[field] for c in candidates})
        axis.set_ticks(values)
        axis.set_ticklabels([f'{value:.3g}' for value in values])
        axis.set_minor_formatter(NullFormatter())
    axes[0].margins(x=.1, y=.15)
    axes[1].set(xlabel='Log horizon (descriptive mean-score bounds)', ylabel=r'$1 / \mathcal{I}_c$ (fitted scalar)')
    axes[1].set_title('Descriptive reach and stability', fontsize=11)
    axes[2].set(xlabel='Fitted β', ylabel='Individual two-direction gain norm')
    axes[2].set_title('Individual response', fontsize=11)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=palette), ax=axes.tolist(),
                 label='Fitted β', fraction=.02, pad=.02)
    fig.subplots_adjust(wspace=.35, right=.86, bottom=.18)
    return _save(fig, path, dpi)


def _accuracy_figure(evaluation, path, dpi, confidence=.95):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = ['All three positive requirements', 'Frozen nearest negative candidate']
    for i, key in enumerate(('positive_class', 'negative_class')):
        row = evaluation[key]
        n = row['n_planned']
        left = 0
        for field, color, label in [('successes', '#407b9d', 'Observed success'),
                                     ('failures', '#c66c34', 'Observed failure'),
                                     ('unresolved', '#cccccc', 'Unresolved')]:
            ax.barh(i, row[field], left=left, color=color, label=label if i == 0 else None)
            left += row[field]
        low, high = row['accuracy_bounds']
        confidence_low, confidence_high = row['confidence_interval']
        accuracy = f'{low:.1%}' if low == high else f'{low:.1%}–{high:.1%}'
        ax.text(n + .3, i, f"{row['successes']}/{n}; {accuracy}\n{confidence:.0%} CI {confidence_low:.1%}–{confidence_high:.1%}", va='center', fontsize=9)
    ax.set(yticks=[0, 1], yticklabels=names, xlabel='Planned independent validation seeds',
           xlim=(0, max(evaluation[k]['n_planned'] for k in ('positive_class', 'negative_class'))*1.55),
           title='Frozen prediction accuracy with uncertainty')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.2), ncol=3, frameon=False, fontsize=9)
    fig.text(.5, .01, f"Primary intersection–union p = {evaluation['primary']['p_value']:.3g}; unresolved cases count adversely in the test.", ha='center', fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1))
    return _save(fig, path, dpi)


def _bank_gain_figure(evaluation, path, dpi):
    import matplotlib.pyplot as plt
    report = evaluation['validation_bank_gain']
    rows = report['candidates']
    fig, ax = plt.subplots(figsize=(max(7, len(rows)*.45), 4.3))
    labels = []
    for i, row in enumerate(rows):
        low, high = row['mean_vector_norm_confidence_interval']
        value = row['norm_of_mean_vector']
        color = '#336eaa' if row['positive_selection'] else '#888888'
        if _finite(value) and _finite(low) and _finite(high):
            ax.errorbar(i, value, yerr=[[value-low], [high-value]], fmt='o', color=color, capsize=3)
        else:
            ax.annotate('unresolved', (i, report['gain_floor']), rotation=90, fontsize=8, ha='center')
        labels.append(row['candidate_id'] + (' *' if row['positive_selection'] else '')
                      + f"\n{row['n_resolved']}/{row['n_planned']} resolved")
    ax.axhline(report['gain_floor'], color='#a45237', ls='--', lw=1)
    ax.set(xticks=range(len(rows)), xticklabels=labels, ylabel='Norm of the bank mean response vector',
        title='Bank steerability conditional on resolved responses')
    ax.tick_params(axis='x', rotation=45)
    fig.text(.5, .01, 'Paired whole-seed bootstrap; unresolved responses remain counted. * Positive selection; dashed line: gain floor.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1))
    return _save(fig, path, dpi)


def _lyapunov_figure(records, path, dpi):
    import matplotlib.pyplot as plt
    rows = [r for r in records if _trusted(r) and _finite(r.get('beta')) and _finite(r.get('lyapunov_exponent'))]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    for converged, marker in ((True, 'o'), (False, 'x')):
        selected = [r for r in rows if bool(r.get('lyapunov_converged')) is converged]
        if selected:
            ax.scatter([r['beta'] for r in selected], [r['lyapunov_exponent'] for r in selected],
                       marker=marker, alpha=.5, s=16, label='Converged' if converged else 'Unresolved convergence')
    ax.axhline(0, color='black', lw=.8)
    ax.set(xlabel='Training-condition fitted β on the same checkpoint', ylabel='Conditional Lyapunov exponent',
           title='Secondary descriptive diagnostic (no pooled crossing fit)')
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, path, dpi)



def _prediction_figure(frozen, records, path, dpi):
    import matplotlib.pyplot as plt
    choices = {s['selected_candidate_id'] for s in frozen['selections'] if s['selected_candidate_id'] is not None}
    choices.update(c['selected_candidate_id'] for c in frozen['comparators'].values() if c['selected_candidate_id'] is not None)
    choices.update(s['negative_candidate_id'] for s in frozen['selections'] if s.get('negative_candidate_id') is not None)
    for selection in frozen['selections']:
        choices.update(selection[field] for field in ('anchor_candidate_id', 'reach_first_candidate_id')
                       if selection.get(field) is not None)
        choices.update(selection.get('fiber', {}).get('member_candidate_ids', []))
    choices = sorted(choices)
    summaries = {r['candidate_id']: r for r in frozen['development']['candidates']}
    seeds = frozen['validation_seeds']
    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(choices)*1.7), 4.5))
    for x, key in enumerate(choices):
        for axis, metric in zip(axes, ('reach', 'stability')):
            bounds = summaries[key]['metrics'][metric]['new_seed_prediction_interval']
            if all(_finite(v) for v in bounds):
                axis.plot([x-.22, x-.22], bounds, color='#336eaa', lw=5, alpha=.7, marker='_', markersize=10,
                          label='Frozen prediction interval, conditional on resolution' if x == 0 else None)
            elif bounds[0] is not None:
                axis.scatter(x-.22, bounds[0], marker='^', color='#336eaa', s=70)
            elif bounds[1] is not None:
                axis.scatter(x-.22, bounds[1], marker='v', color='#336eaa', s=70)
            for row in records:
                if row['candidate_id'] != key:
                    continue
                offset = .35*(seeds.index(row['seed'])/(len(seeds)-1)-.5)
                if metric == 'reach' and _trusted(row):
                    low, high = horizon_log_bounds(row.get('horizon'))
                    if low is not None and high is not None:
                        axis.plot([x+offset, x+offset], [low, high], color='#c66c34', alpha=.35, lw=.8)
                    elif low is not None:
                        axis.scatter(x+offset, low, marker='^', color='#c66c34', alpha=.5, s=12)
                    elif high is not None:
                        axis.scatter(x+offset, high, marker='v', color='#c66c34', alpha=.5, s=12)
                elif _trusted(row) and _finite(row.get('information')) and row['information'] > 0:
                    axis.scatter(x+offset, 1/row['information'], color='#c66c34', alpha=.5, s=12)
    labels = []
    for key in choices:
        rows = [r for r in records if r['candidate_id'] == key]
        usable = sum(_trusted(r) and _finite(r.get('information')) and horizon_log_bounds(r.get('horizon')) != [None, None] for r in rows)
        labels.append(f'{key}\n{usable}/{len(seeds)} coordinates resolved')
    for axis, label in zip(axes, ('Log mean-score horizon (descriptive)', r'$1 / \mathcal{I}_c$ (fitted scalar)')):
        axis.set(xticks=range(len(choices)), xticklabels=labels, ylabel=label,
                 xlabel='Frozen selected physical controls')
        axis.tick_params(axis='x', rotation=35)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Descriptive coordinate predictions and fresh-seed observations')
    fig.text(.5, .01, 'Orange: observed intervals or points; triangles: censoring. Missing observations remain unresolved.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .04, 1, .95))
    return _save(fig, path, dpi)

def plot(data_dir, output_dir=None, dpi=None):
    """Recompute inference from archived records; never infer missing runs away."""
    data_dir, out = Path(data_dir), Path(output_dir or data_dir)
    out.mkdir(parents=True, exist_ok=True)
    dpi = DPI_COMPLEX if dpi is None else dpi
    if dpi < 400:
        raise ValueError('Navigation publication figures require at least 400 dpi')
    if resolve_artifact(data_dir/'exchange_identity.json').exists():
        from rstlib.analysis.navigation_exchange import analyze_exchange
        return analyze_exchange(data_dir, out, dpi=dpi)
    if resolve_artifact(data_dir/'mechanism_identity.json').exists():
        from rstlib.analysis.navigation_mechanism import analyze_mechanism
        return analyze_mechanism(data_dir, out, dpi=dpi)
    if resolve_artifact(data_dir/'fiber_identity.json').exists():
        from rstlib.analysis.navigation_followup import analyze_fiber
        return analyze_fiber(data_dir, out, dpi=dpi)
    if resolve_artifact(data_dir/'precision_identity.json').exists():
        from rstlib.analysis.navigation_followup import analyze_precision
        return analyze_precision(data_dir, out, dpi=dpi)
    if resolve_artifact(data_dir/'reach_identity.json').exists():
        from rstlib.analysis.navigation_reach import analyze_reach
        return analyze_reach(data_dir, out, dpi=dpi)
    if resolve_artifact(data_dir/'readout_identity.json').exists():
        from rstlib.analysis.navigation_readout import analyze_readout
        return analyze_readout(data_dir, out, dpi=dpi)
    if resolve_artifact(data_dir/'scaling_identity.json').exists():
        from rstlib.analysis.navigation_scaling import analyze_scaling
        return analyze_scaling(data_dir, out, dpi=dpi)
    if resolve_artifact(data_dir/'measurement_identity.json').exists():
        from rstlib.analysis.navigation_measurement import analyze_measurement
        return analyze_measurement(data_dir, out, dpi=dpi)
    development_map, frozen, evaluation, candidates = None, None, None, None
    cfg, budget = _read(data_dir/'resolved_config.json'), _read(data_dir/'planned_budget.json')
    report = planning_report(cfg, budget)
    paths = [_budget_figure(report, out/'exp3_navigation_budget.png', dpi)]
    write_csv(out/'navigation_power_planning.csv.gz', report['missingness_power_scenarios'])
    paths.append(out/'navigation_power_planning.csv.gz')
    records_file = resolve_artifact(data_dir/'bank_records.json')
    report['stage'] = cfg['navigation']['stage']
    pilot_file = resolve_artifact(data_dir/'pilot_timing_report.json')
    if pilot_file.exists():
        report['pilot_timing'] = _read(pilot_file)
    resume_file = resolve_artifact(data_dir/'resume_events.json')
    if resume_file.exists():
        audit = _read(resume_file)
        if content_hash(audit['payload']) != audit['sha256']:
            raise ValueError('resume event audit digest mismatch')
        events = audit['payload']['events']
        report['resume_audit'] = dict(events=events, event_count=len(events),
            resumed_network_count=len({(e['candidate_id'], e['seed']) for e in events}),
            scope='Committed continuation attempts; no bitwise CUDA replay guarantee.')
    if records_file.exists():
        records = _read(records_file)
        manifest = _read(data_dir/'network_manifest.json')
        if manifest.get('bank_records_sha256') != content_hash(records):
            raise ValueError('bank records differ from their archived manifest')
        candidates = _read(data_dir/'candidates.json')
        report['bank'] = dict(planned_points=len(manifest['networks']), archived_points=len(records),
            planned_seeds=len(manifest['planned_seeds']), status=manifest['status'],
            numerically_failed_points=sum(r.get('status') == 'numerical_failure' for r in records),
            scope='No removal or complete-case substitution in primary inference.')
        if report['stage'] == 'development' and manifest['status'] == 'complete':
            inference_cfg = {k: cfg['navigation'][k] for k in navigation_config() if k in cfg['navigation']}
            development_map = summarize_development(records, candidates, manifest['planned_seeds'], inference_cfg)
            write_json(out/'development_map.json.gz', development_map)
            paths.append(out/'development_map.json.gz')
            report['qualified_candidates'] = sum(r['admissible'] is True for r in development_map['candidates'])
            report['development_prediction_coverage'] = development_prediction_coverage(
                records, candidates, manifest['planned_seeds'], inference_cfg)
            report['resolved_beta_range'] = [min((r['beta'] for r in records if _trusted(r) and _finite(r.get('beta'))), default=None),
                                            max((r['beta'] for r in records if _trusted(r) and _finite(r.get('beta'))), default=None)]
        paths.append(_bank_figure(records, candidates, out/'exp3_navigation_chart.png', dpi))
        if all(k in cfg.get('shared', {}) for k in ('tau_min', 'tau_max')):
            from rstlib.analysis.navigation_evidence import summarize_evidence, evidence_figure
            lfile = resolve_artifact(data_dir/'lyapunov.json')
            evidence = summarize_evidence(records, candidates, manifest['planned_seeds'], cfg,
                lyapunov=_read(lfile) if lfile.exists() else [])
            write_json(out/'navigation_scientific_evidence.json.gz', evidence)
            paths.append(out/'navigation_scientific_evidence.json.gz')
            paths.append(evidence_figure(evidence, out/'exp3_measured_tradeoffs.png', dpi))
        lyap = _lyapunov_figure(records, out/'exp3_navigation_lyapunov.png', dpi)
        if lyap:
            paths.append(lyap)
    frozen_file = resolve_artifact(data_dir/'frozen_navigation.json')
    if frozen_file.exists():
        envelope = _read(frozen_file)
        if content_hash(envelope['payload']) != envelope['sha256']:
            raise ValueError('frozen navigation envelope hash mismatch')
        frozen = envelope['payload']['frozen']
        validate_freeze(frozen)
        report['frozen_selections'] = frozen['selections']
        report['secondary_comparators'] = frozen.get('comparators')
        report['frozen_missingness_review'] = frozen.get('missingness_review')
        report['frozen_power_qualification'] = frozen['power_qualification']
        report['development_negative_chart'] = frozen['development_negative_chart']
        write_csv(out/'navigation_development_negative_chart.csv.gz', frozen['development_negative_chart']['rows'])
        paths.append(out/'navigation_development_negative_chart.csv.gz')
        if report['stage'] == 'validation':
            evaluation = evaluate_navigation(frozen, _read(records_file))
            write_json(out/'analysis_navigation_evaluation.json.gz', evaluation)
            paths.append(out/'analysis_navigation_evaluation.json.gz')
            report['primary'] = evaluation['primary']
            report['validation_bank_gain'] = evaluation['validation_bank_gain']
            report['full_chart_negative_descriptive'] = evaluation['full_chart_negative_descriptive']
            report['validation_lyapunov'] = evaluation['validation_lyapunov']
            write_csv(out/'navigation_validation_negative_chart.csv.gz', evaluation['full_chart_negative_descriptive']['rows'])
            paths.append(out/'navigation_validation_negative_chart.csv.gz')
            write_csv(out/'navigation_attainment.csv.gz', evaluation['attainment_table']['rows'])
            paths.append(out/'navigation_attainment.csv.gz')
            paths.append(_prediction_figure(frozen, _read(records_file), out/'exp3_navigation_predictions.png', dpi))
            paths.append(_accuracy_figure(evaluation, out/'exp3_navigation_accuracy.png', dpi, frozen['config']['confidence']))
            paths.append(_bank_gain_figure(evaluation, out/'exp3_navigation_bank_gain.png', dpi))
            from rstlib.analysis.navigation_achieved import summarize_achieved, write_achieved
            achieved = summarize_achieved(records, frozen, manifest['planned_seeds'], evaluation)
            paths.extend(write_achieved(achieved, out, sources=[records_file,
                resolve_artifact(data_dir/'network_manifest.json'), frozen_file], dpi=dpi))
            profile = cfg.get('profile', {})
            profile = profile.get('name') if isinstance(profile, dict) else profile
            if profile == 'full':
                if next((data_dir/'measurements').glob('*_frozen.npz'), None) is not None:
                    from diagnostics.navigation_spectral_ccdf import analyze_validation
                    paths.extend(analyze_validation(data_dir, out/'spectral_regime', dpi=dpi))
                    spectral = json.loads((out/'spectral_regime/summary.json').read_text())
                    report['spectral_regime'] = {key: spectral[key] for key in
                        ('n_planned', 'n_available', 'n_numerical_failures', 'n_controls',
                         'measurement', 'missingness', 'ccdf_at_ten_control_medians_range')}
                else:
                    report['spectral_regime'] = dict(status='unavailable',
                        reason='No frozen-origin spectra in this archive; compact metadata-only analysis remains supported.')
    if frozen is not None:
        development_map = frozen['development']
        if candidates is None:
            candidates = frozen['candidates']
    if development_map is not None:
        from rstlib.analysis.navigation_pareto import summarize_front, front_figure, fiber_table, fiber_validation_figure
        front = summarize_front(development_map, candidates, frozen, evaluation)
        if front['prediction_coverage'] is None:
            front['prediction_coverage'] = report.get('development_prediction_coverage')
        report['pareto_navigation'] = front
        write_json(out/'navigation_pareto.json.gz', front)
        paths.append(out/'navigation_pareto.json.gz')
        paths.append(front_figure(front, out/'exp3_navigation_pareto.png', dpi))
        if front['prediction_coverage'] is not None:
            write_csv(out/'navigation_prediction_coverage.csv.gz', front['prediction_coverage']['candidates'])
            paths.append(out/'navigation_prediction_coverage.csv.gz')
        if frozen is not None:
            write_csv(out/'navigation_fiber_comparisons.csv.gz', fiber_table(frozen, evaluation))
            paths.append(out/'navigation_fiber_comparisons.csv.gz')
            if evaluation is not None:
                fiber_plot = fiber_validation_figure(frozen, evaluation, out/'exp3_navigation_fibers.png', dpi)
                if fiber_plot is not None:
                    paths.append(fiber_plot)
    write_json(out/'navigation_analysis.json.gz', report)
    paths.append(out/'navigation_analysis.json.gz')
    sources = [resolve_artifact(data_dir/name) for name in ('resolved_config.json', 'planned_budget.json',
        'candidates.json', 'source_hashes.json', 'bank_records.json', 'network_manifest.json', 'frozen_navigation.json',
        'pilot_timing_report.json', 'resume_events.json', 'lyapunov.json')]
    write_json(out/'navigation_figure_sources.json.gz', dict(dpi=dpi,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources if p.exists()},
        analysis_source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__), Path(__file__).with_name('navigation_pareto.py'),
             Path(__file__).with_name('navigation_evidence.py'),
             Path(__file__).with_name('navigation_achieved.py'),
             Path(__file__).resolve().parents[2]/'diagnostics/navigation_spectral_ccdf.py',
             Path(__file__).resolve().parents[1]/'core/rnn_navigation.py')},
        artifact_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        scope='Artifact-only report; no manuscript export or network training.'))
    return paths + [out/'navigation_figure_sources.json.gz']
