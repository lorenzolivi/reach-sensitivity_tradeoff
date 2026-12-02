"""Saved-spectrum Fisher diagnostics, separate from frozen navigation inference.

All planned control/seed rows remain in the tables. Empirical log-time variance
is a distributional observable, never substituted for fitted model information.
The cap sweep is descriptive: it cannot change a registered control or verdict.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from diagnostics.canonical_scaling_exchange import tail_quantities, response_components
from diagnostics import navigation_information_check
from rstlib.core import navigation_storage as storage
from rstlib.core import rnn_navigation as nav

CONTRACT = "navigation_saved_spectrum_fisher_review_v1"
ROOT = Path(__file__).resolve().parents[2]
SPECTRAL_FIELDS = ("beta", "information", "variance", "mean_log_tau", "ks", "ks_uniform",
                   "beta_times_width", "truncation_ratio", "ratio", "local_gamma_c",
                   "uniform_mean_ratio", "uniform_variance_ratio", "tau_95")
QUALITY_FIGURE_NAMES = ("exp3_fisher_information_variance.png", "exp3_fisher_variance_ratio.png",
                        "exp3_fisher_ks_distances.png")


def _finite(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value)


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def _write_json(path, value):
    text = json.dumps(_clean(value), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with storage._atomic_binary(path) as stream:
        stream.write(text.encode())


def _output_guard(output, sources, phase):
    for source in sources:
        source = Path(source).resolve()
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Fisher output must be separate from every source archive')
    marker = output/'fisher_review.json'
    if output.exists() and any(output.iterdir()):
        if not marker.is_file():
            raise ValueError('Nonempty Fisher output lacks its analysis provenance')
        old = json.loads(marker.read_text())
        if old.get('contract') != CONTRACT or old.get('phase') != phase:
            raise ValueError('Fisher output belongs to another analysis or phase')


def _write_csv(path, rows):
    rows = [_clean(r) for r in rows]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                         for k, v in row.items()} for row in rows)


def _interval(values, confidence=.95):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if len(finite) != len(values) or len(finite) < 2:
        return [None, None]
    alpha = (1-confidence)/2
    return np.quantile(finite, [alpha, 1-alpha]).tolist()


def _draw_means(values, indices):
    """Shared planned-seed draws, normalized over each resolved paired subset."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    valid = np.isfinite(values).all(axis=1)
    sampled = values[indices]
    mask = valid[indices]
    count = mask.sum(axis=1)
    sums = np.where(mask[:, :, None], sampled, 0.).sum(axis=1)
    return np.divide(sums, count[:, None], out=np.full_like(sums, np.nan), where=count[:, None] > 0), valid


def mean_summary(values, indices, confidence=.95):
    draws, valid = _draw_means(values, indices)
    x = np.asarray(values, dtype=float)
    return dict(mean=float(x[valid].mean()) if valid.any() else None,
                interval=_interval(draws[:, 0], confidence), n_planned=len(values),
                n_resolved=int(valid.sum()), n_unresolved=int((~valid).sum()),
                empty_bootstrap_replicates=int((~np.isfinite(draws[:, 0])).sum()))


def spectrum_rows(bundle):
    from rstlib.analysis.plot_navigation_front import _complete_grid
    _complete_grid(bundle["records"], bundle["candidates"], bundle["seeds"])
    shared = bundle["cfg"]["shared"]
    lo, hi = shared["tau_min"], shared["tau_max"]
    width = math.log(hi/lo)
    roots = [Path(p) for p in bundle["sources"]]
    rows, inputs = [], {}
    for record in bundle["records"]:
        cid, seed = record["candidate_id"], record["seed"]
        row = dict(experiment="navigation", kind="frozen", control_id=cid, candidate_id=cid,
                   seed=seed, kappa=record["kappa_act"], eta=record["eta_G"],
                   planned=True, archive_status=record["status"], resolved=False,
                   response_available=False, response_planned=record.get("response_planned"),
                   exclusion="spectrum_unavailable", family_adequate=None,
                   **{k: None for k in SPECTRAL_FIELDS})
        paths = [p/"measurements"/f"{cid}_s{seed}_frozen.npz" for p in roots]
        present = [p for p in paths if p.is_file()]
        if len(present) > 1:
            raise storage.CheckpointIntegrityError(f"duplicate spectrum for {cid}/{seed}")
        if not present:
            if record.get("status") != "numerical_failure":
                raise storage.CheckpointIntegrityError(f"missing saved spectrum for {cid}/{seed}")
            row["exclusion"] = "numerical_failure_before_saved_spectrum"
            rows.append(row)
            continue
        path = present[0]
        inputs[str(path.resolve())] = storage._sha_file(path)
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["model_sha256"].item()) != record.get("origin_model_sha256"):
                raise storage.CheckpointIntegrityError(f"spectrum model identity differs for {cid}/{seed}")
            tau = np.asarray(archive["tau_all"], dtype=float).ravel()
        if not len(tau) or not np.isfinite(tau).all() or np.any(tau <= 0):
            raise storage.CheckpointIntegrityError(f"invalid saved time scales for {cid}/{seed}")
        q = tail_quantities(tau, lo, hi, ks_tolerance=shared["family_ks_tolerance"],
                            beta_floor=shared["beta_resolution_floor"], beta_upper=shared["beta_fit_upper"])
        row.update(q, spectrum_path=str(path.resolve()), tau_95=float(np.quantile(tau, .95)))
        y = np.sort(np.log(tau[(tau > lo) & (tau < hi)]/lo))
        if len(y):
            cdf = y/width
            row["ks_uniform"] = float(max(np.max(np.arange(1, len(y)+1)/len(y)-cdf),
                                               np.max(cdf-np.arange(len(y))/len(y))))
            row["uniform_mean_ratio"] = float(np.mean(y)/(width/2))
            row["uniform_variance_ratio"] = float(np.var(y)/(width*width/12))
        discrepancies = {}
        for measured, archived in (("beta", "beta_diagnostic"), ("information", "information_diagnostic"),
                                   ("variance", "empirical_information"), ("ks", "family_ks")):
            a, b = row.get(measured), record.get(archived)
            if _finite(a) and _finite(b):
                discrepancies[measured] = abs(a-b)
                if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10):
                    raise storage.CheckpointIntegrityError(f"saved-spectrum reduction differs: {cid}/{seed}/{measured}")
        row["archive_max_discrepancy"] = max(discrepancies.values(), default=0.)
        row["resolved"] = bool(q["resolved"] and nav._fitted_measurement_trusted(record))
        row["exclusion"] = "" if row["resolved"] else q.get("failure") or "origin_measurement_untrusted"
        row["family_adequate"] = not q["flagged"] if q["flagged"] is not None else None
        gain = nav.directional_gain(record)
        response_available = row["resolved"] and nav._response_measurement_trusted(record) and _finite(gain)
        row.update(response_available=bool(response_available), gain_norm=gain if response_available else None,
                   pullback=row["information"]*gain**2 if response_available else None,
                   response_kappa=record.get("gain_kappa"), response_eta=record.get("gain_eta"),
                   response_stationary=record.get("response_stationary"),
                   task_retention_passed=record.get("task_retention_passed"))
        if response_available and _finite(record.get("scalar_pullback_trace")):
            if not math.isclose(row["pullback"], record["scalar_pullback_trace"], rel_tol=1e-9, abs_tol=1e-10):
                raise storage.CheckpointIntegrityError(f"archived pullback differs for {cid}/{seed}")
        rows.append(row)
    return rows, inputs


def control_summaries(rows, candidates, seeds, indices, inference):
    indexed = {(r["candidate_id"], r["seed"]): r for r in rows}
    out = []
    for candidate in candidates:
        cid = candidate["candidate_id"]
        bank = [indexed[cid, seed] for seed in seeds]
        item = dict(candidate_id=cid, kappa_act=candidate["kappa_act"], eta_G=candidate["eta_G"],
                    n_planned=len(seeds), spectral_resolved=sum(r["resolved"] for r in bank),
                    response_resolved=sum(r["response_available"] for r in bank),
                    failed_seed_ids=[r["seed"] for r in bank if r["archive_status"] == "numerical_failure"],
                    spectral_unresolved_seed_ids=[r["seed"] for r in bank if not r["resolved"]],
                    response_unavailable_seed_ids=[r["seed"] for r in bank if not r["response_available"]],
                    family_adequate=sum(r["family_adequate"] is True for r in bank),
                    family_flagged=sum(r["family_adequate"] is False for r in bank),
                    metrics={})
        for key in (*SPECTRAL_FIELDS, "gain_norm", "pullback"):
            values = [r.get(key) if r["resolved"] and _finite(r.get(key)) else np.nan for r in bank]
            item["metrics"][key] = mean_summary(values, indices, inference["confidence"])
        out.append(item)
    return out


def control_pairs(candidates):
    """All physically adjacent diffusion controls plus fixed path endpoints."""
    pairs = []
    for drift in sorted({c["kappa_act"] for c in candidates}):
        controls = sorted([c for c in candidates if c["kappa_act"] == drift], key=lambda c:(c["eta_G"], c["candidate_id"]))
        for first, second in zip(controls, controls[1:]):
            pairs.append(("adjacent", first, second))
        if len(controls) > 2:
            pairs.append(("path_endpoints", controls[0], controls[-1]))
    return pairs


def paired_diagnostics(rows, candidates, seeds, indices, confidence=.95):
    indexed = {(r["candidate_id"], r["seed"]): r for r in rows}
    contrasts, pairs = [], []
    response_fields = ("beta", "gain_norm", "information", "variance")
    for kind, first, second in control_pairs(candidates):
        cid0, cid1 = first["candidate_id"], second["candidate_id"]
        block, spectral = [], []
        for seed in seeds:
            a, b = indexed[cid0, seed], indexed[cid1, seed]
            valid_spectrum = bool(a["resolved"] and b["resolved"])
            valid_response = bool(valid_spectrum and a["response_available"] and b["response_available"]
                and all(_finite(r.get(k)) and r[k] > 0 for r in (a,b) for k in response_fields))
            delta = [math.log(b[k])-math.log(a[k]) for k in response_fields] if valid_response else [np.nan]*4
            block.append(delta)
            item = dict(pair_kind=kind, first_control=cid0, second_control=cid1, seed=seed, planned=True,
                        spectral_pair_resolved=valid_spectrum, response_pair_resolved=valid_response,
                        first_exclusion=a.get("exclusion"), second_exclusion=b.get("exclusion"),
                        first_response_available=a["response_available"], second_response_available=b["response_available"])
            item.update({"delta_log_"+k:v for k,v in zip(response_fields,delta)})
            values = {k:b[k]-a[k] if valid_spectrum and _finite(a.get(k)) and _finite(b.get(k)) else np.nan
                      for k in ("beta", "information", "variance", "mean_log_tau", "ks_uniform", "tau_95")}
            spectral.append(values)
            pairs.append(item)
        matrix = np.asarray(block)
        draws, mask = _draw_means(matrix, indices)
        estimate = response_components(*matrix[mask].T) if mask.any() else response_components([],[],[],[])
        components = []
        for draw in draws:
            components.append(response_components(*[[value] for value in draw]))
        denominator_interval = _interval(draws[:, 0], confidence)
        denominator_resolved = (all(_finite(x) for x in denominator_interval)
                               and (denominator_interval[0] > 0 or denominator_interval[1] < 0))
        item = dict(pair_kind=kind, first_control=cid0, second_control=cid1, kappa_act=first["kappa_act"],
                    first_eta=first["eta_G"], second_eta=second["eta_G"], n_planned=len(seeds),
                    n_spectral_pairs=sum(r["spectral_pair_resolved"] for r in pairs[-len(seeds):]),
                    n_response_pairs=int(mask.sum()), response_unavailable_seed_ids=[s for s,ok in zip(seeds,mask) if not ok],
                    delta_log_beta_interval=denominator_interval, ratio_denominator_resolved=denominator_resolved,
                    spectral_differences={k:mean_summary([r[k] for r in spectral],indices,confidence) for k in spectral[0]},
                    response_components={})
        slopes = {"response_exponent_p", "gamma_c_section", "gamma_variance_proxy", "fitted_product_exponent", "spread_product_exponent"}
        for key,value in estimate.items():
            distribution = [r[key] for r in components]
            bounds = _interval(distribution,confidence)
            status = "resolved" if all(_finite(x) for x in bounds) else "unavailable"
            if key in slopes and not denominator_resolved:
                bounds, status = [None,None], "unresolved_log_beta_denominator"
            item["response_components"][key] = dict(estimate=value, interval=bounds, interval_status=status)
        error = [abs(r["fitted_identity_error"]) for r in components if _finite(r["fitted_identity_error"])]
        item["maximum_bootstrap_identity_error"] = max(error,default=None)
        contrasts.append(item)
    return contrasts, pairs


def cap_sweep(bank_summary, ceiling, gain_floor):
    """Descriptive validation sweep using the original common bank conditions.

    No beta upper margin, reach requirement or family-fit gate is introduced.
    The added constraint uses the signed-mean vector bound, not mean norms.
    """
    candidates = []
    for row in bank_summary["candidates"]:
        mean = row["metrics"]["information"]["mean_interval"]
        information = mean[0] if len(mean)==2 and mean[0]==mean[1] and _finite(mean[0]) else None
        gain = row["gain"]
        bounds = gain["mean_vector_norm_confidence_interval"]
        lower = bounds[0] if bounds else None
        candidates.append(dict(candidate_id=row["candidate_id"], mean_information=information,
            common_measurement_qualified=row["common_measurement_qualified"],
            bank_gain_lower=lower, bank_gain_verified=gain["verified"],
            bank_gain_usable=gain["usable"], n_origin_resolved=row["origin_resolution"]["n_resolved"],
            n_response_resolved=gain["n_resolved"], n_planned=row["n_planned"],
            known_common_violation=row["known_common_violation"],
            information_mean_interval=row["metrics"]["information"]["mean_confidence_interval"]))
    thresholds = sorted({0.,ceiling,*[r["mean_information"] for r in candidates if _finite(r["mean_information"])]})
    rows=[]
    for cap in thresholds:
        for floor in (False,True):
            eligible = [r for r in candidates if r["common_measurement_qualified"] is True
                        and _finite(r["mean_information"]) and r["mean_information"]<=cap
                        and (not floor or r["bank_gain_usable"] is True and _finite(r["bank_gain_lower"])
                             and r["bank_gain_lower"]>=gain_floor)]
            chosen = min(eligible,key=lambda r:(-r["mean_information"],r["candidate_id"])) if eligible else None
            rows.append(dict(information_cap=cap,with_response_floor=floor,gain_floor=gain_floor if floor else None,
                eligible_candidate_ids=[r["candidate_id"] for r in eligible],selected_candidate_id=chosen["candidate_id"] if chosen else None,
                selected_mean_information=chosen["mean_information"] if chosen else None,
                selected_reciprocal_mean_information=1/chosen["mean_information"] if chosen else None,
                selected_bank_gain_lower=chosen["bank_gain_lower"] if chosen else None,
                status="selected" if chosen else "no_qualified_candidate"))
    return candidates,rows


def _figures(report, output, dpi):
    render_quality_figures(report, output, dpi)
    render_cap_path(report["cap_path"], output/"exp3_fisher_cap_path.png", dpi)


def render_quality_figures(report, output, dpi=600):
    """Render the spectral levels, per-network variance ratios and KS distances from saved control means."""
    from itertools import cycle
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    palette = ("#247a78", "#ce7730", "#725c9c")
    drifts = sorted({row["kappa_act"] for row in report["controls"]})
    groups = []
    for drift, color in zip(drifts, cycle(palette)):
        controls = sorted((row for row in report["controls"] if row["kappa_act"] == drift),
                          key=lambda row: row["eta_G"])
        groups.append((drift, color, controls))

    panels = (
        (QUALITY_FIGURE_NAMES[0], r"Mean variance of $\log(\tau/\tau_{\min})$",
         (("information", r"Fitted $\mathcal{I}_c(\widehat\beta_T)$"), ("variance", r"Empirical $\widehat V$")),
         (report["window"]["information_ceiling"], r"Fisher ceiling $c^2/12$")),
        (QUALITY_FIGURE_NAMES[1], r"Mean ratio $\langle\widehat V/\mathcal{I}_c(\widehat\beta_T)\rangle$",
         (("ratio", None),), (1., "Equal variances")),
        (QUALITY_FIGURE_NAMES[2], "Mean KS distance",
         (("ks_uniform", r"Log-uniform $K_0$"), ("ks", r"Fitted law $K_{\rm fit}$")), None),
    )
    styles = (dict(linestyle="-", marker="o"), dict(linestyle="--", marker="s", markerfacecolor="white"))
    output = Path(output)
    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 12}):
        for name, ylabel, series, reference in panels:
            fig, ax = plt.subplots(figsize=(5.5, 3.7))
            fig.subplots_adjust(left=.145, right=.975, bottom=.265, top=.855)
            keys = []
            for (field, label), style in zip(series, styles):
                if label:
                    keys.append(Line2D([], [], color=".22", label=label, **style, ms=4, lw=1.3))
                for _, color, controls in groups:
                    points = [(row["metrics"]["beta"]["mean"], row["metrics"][field]) for row in controls]
                    points = [(x, metric) for x, metric in points if _finite(x) and _finite(metric["mean"])]
                    ax.plot([x for x, _ in points], [metric["mean"] for _, metric in points],
                            color=color, **style, ms=4, lw=1.3, mew=.9)
                    for x, metric in points:
                        low, high = metric["interval"]
                        if _finite(low) and _finite(high):
                            ax.vlines(x, low, high, color=color, lw=.8)
            if reference:
                value, label = reference
                keys.append(ax.axhline(value, linestyle=":", color=".35", linewidth=1.1, label=label))
            ax.margins(y=.07)
            ax.set(xlabel=r"Mean fitted exponent $\langle\widehat\beta_T\rangle$", ylabel=ylabel)
            ax.spines[["top", "right"]].set_visible(False)
            # Anchor the baseline to the axes box. Refitting a spectrum can
            # change the last bit of beta and move a data-scaled spine by a pixel.
            ax.spines["bottom"].set_transform(ax.transAxes)
            ax.spines["bottom"].set_bounds(0., 1.)
            fig.legend(handles=keys, loc="upper center", ncol=len(keys), frameon=False, fontsize=11,
                       columnspacing=1.5, handlelength=1.8, handletextpad=.5)
            drift_keys = [Line2D([], [], color=color, lw=2, label=rf"$\kappa_{{\rm act}}={drift:g}$")
                          for drift, color, _ in groups]
            if drift_keys:
                fig.legend(handles=drift_keys, loc="lower center", ncol=len(drift_keys), frameon=False,
                           fontsize=11, columnspacing=1.5, handlelength=1.8, handletextpad=.5)
            fig.savefig(output/name, dpi=dpi, facecolor="white")
            plt.close(fig)


def render_cap_path(cap_path, path, dpi=600):
    """Plot the selected control's fitted information at each tested cap."""
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 12}):
        fig, ax = plt.subplots(figsize=(6.5, 3.7))
        for floor, color, style in ((False, "#ce7730", "-"), (True, "#247a78", "--")):
            rows = [row for row in cap_path if row["with_response_floor"] == floor]
            label = (f"With a response floor of {rows[0]['gain_floor']:g}" if floor
                     else "Without a response floor")
            ax.step([row["information_cap"] for row in rows],
                    [row["selected_mean_information"] for row in rows],
                    where="post", color=color, linestyle=style, label=label)
        ax.set(xlabel=r"Maximum allowed Fisher information $\mathcal{I}_{\max}$",
               ylabel="Mean fitted Fisher information\nat the selected control")
        ax.legend(frameon=False, fontsize=11, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, dpi=dpi, facecolor="white")
        plt.close(fig)


def analyze(bundle, output, *, replicates=2000, seed=20261427, dpi=600):
    if replicates<200 or dpi<400:
        raise ValueError('Fisher review requires >=200 seed bootstrap replicates and >=400 dpi')
    if bundle['cfg']['navigation'].get('stage') not in ('development','validation'):
        raise ValueError('Fisher review requires a development or validation bank')
    output=Path(output).resolve()
    phase = bundle['cfg']['navigation']['stage']
    _output_guard(output, bundle['sources'], phase)
    rows,inputs=spectrum_rows(bundle)
    for source in bundle['sources']:
        for name in ('bank_records.json','resolved_config.json','network_manifest.json','frozen_navigation.json','candidates.json'):
            p=storage.resolve_artifact(Path(source)/name)
            if p.is_file():inputs[str(p.resolve())]=storage._sha_file(p)
    seeds=bundle['seeds'];indices=np.random.default_rng(seed).integers(0,len(seeds),(replicates,len(seeds)))
    inference=nav.navigation_config(**{k:v for k,v in bundle['cfg']['navigation'].items() if k in nav.navigation_config()})
    controls=control_summaries(rows,bundle['candidates'],seeds,indices,inference)
    contrasts,pairs=paired_diagnostics(rows,bundle['candidates'],seeds,indices,inference['confidence'])
    bank=nav.summarize_development(bundle['records'],bundle['candidates'],seeds,inference)
    width=math.log(bundle['cfg']['shared']['tau_max']/bundle['cfg']['shared']['tau_min']);ceiling=width**2/12
    cap_candidates,cap_path=cap_sweep(bank,ceiling,inference['gain_floor'])
    information_check=navigation_information_check.analyze(rows,replicates=replicates,seed=seed+1)
    frozen_comparator=None
    for source in bundle['sources']:
        p=storage.resolve_artifact(Path(source)/'frozen_navigation.json')
        if p.is_file():frozen_comparator=storage.read_json(p)['payload']['frozen']['comparators'].get('fisher')
    report=dict(contract=CONTRACT,status='complete',phase=phase,
        generated_utc=datetime.now(timezone.utc).isoformat(),
        n_operating_points=len(bundle['candidates']),n_planned_networks=len(rows),planned_seeds=seeds,
        numerical_failures=sum(r['archive_status']=='numerical_failure' for r in rows),
        spectra_available=sum('spectrum_path' in r for r in rows),spectra_resolved=sum(r['resolved'] for r in rows),
        responses_resolved=sum(r['response_available'] for r in rows),
        window=dict(tau_min=bundle['cfg']['shared']['tau_min'],tau_max=bundle['cfg']['shared']['tau_max'],log_width=width,
                    information_ceiling=ceiling,uniform_mean=width/2,uniform_variance=ceiling),
        controls=controls,paired_contrasts=contrasts,cap_candidates=cap_candidates,cap_path=cap_path,
        frozen_fisher_comparator=frozen_comparator,
        source_sha256=inputs,source_verification=bundle['provenance'],
        bootstrap=dict(replicates=replicates,seed=seed,planned_seed_indices_sha256=nav.content_hash(indices),
            confidence=inference['confidence'],unit='whole training seed, paired across controls; same resamples for p,gamma_c,and product',
            missingness='All planned rows remain; descriptive means/contrasts condition on available values/pairs with planned-seed resampling. No failed seeds replaced.',
            scope='Pointwise descriptive intervals, not simultaneous bands or registered primary tests.'),
        cap_rule=dict(common='Original bank common_measurement_qualified from frozen navigation rules, evaluated descriptively on this bank.',
            response='Lower confidence bound of norm of mean signed response vector >= gain_floor; >=90% response resolution required.',
            excludes='No band beta upper margin, reach requirement or family-adequacy filter added.',
            information='Mean fitted information cap, reciprocal of that mean; not mean reciprocal nor primary prediction bound.',
            tie='candidate ID',bootstrap=bank['bootstrap'],primary_selection_changed=False),
        interpretation=dict(empirical_variance='Observed variance of log time scales, not Fisher information of the unknown empirical law; not bounded by the canonical information ceiling.',
            family='All fitted-family flags retained; comparison with log-uniform is separate from fit adequacy. A trend toward a reference is not agreement with it.',
            pullback='Finite-time two-log-control response norm times frozen-origin fitted information. Not full stationary-law Fisher information or determinant.',
            slopes='Finite paired secants; 2p-gamma_c is algebraic. Product attenuation is assessed from actual paired change. An unresolved log-beta denominator gives no resolved slope interval.',
            cap_path='Exploratory description of this measured bank; does not reselect the registered front or alter primary validation.',
            unmeasured=['Full stationary-law Fisher matrix/determinant','Asymptotic exponent of a noncanonical family','Population-wide neighborhood equivalence from finite-window compression']))
    output.mkdir(parents=True,exist_ok=True)
    _write_json(output/'fisher_review.json',dict(contract=CONTRACT,status='running',phase=phase,source_sha256=inputs))
    _write_csv(output/'fisher_networks.csv',rows)
    _write_csv(output/'fisher_controls.csv',controls)
    _write_csv(output/'fisher_paired_contrasts.csv',contrasts)
    _write_csv(output/'fisher_seed_pairs.csv',pairs)
    _write_csv(output/'fisher_cap_candidates.csv',cap_candidates)
    _write_csv(output/'fisher_cap_path.csv',cap_path)
    _write_json(output/'information_quality.json',information_check)
    _figures(report,output,dpi)
    if any(storage._sha_file(Path(p))!=h for p,h in inputs.items()):
        raise storage.CheckpointIntegrityError('Fisher analysis input changed during saved-data analysis')
    report['analysis_source_sha256']={str(p.resolve()):storage._sha_file(p) for p in (
        Path(__file__), Path(navigation_information_check.__file__), ROOT/'diagnostics/canonical_scaling_exchange.py',
        ROOT/'rstlib/analysis/plot_navigation_front.py', ROOT/'rstlib/core/navigation_artifacts.py',
        ROOT/'rstlib/core/forced_spectrum.py', Path(nav.__file__), Path(storage.__file__))}
    report['artifact_sha256']={p.name:storage._sha_file(p) for p in sorted(output.iterdir()) if p.is_file() and p.name not in ('fisher_review.json','fisher_report.txt','exp3_fisher_quality.png')}
    _write_json(output/'fisher_review.json',report)
    lines=[f"Experiment 3 Fisher-side saved-data review ({report['phase']})",'',
        f"Planned: {len(rows)} networks at {len(controls)} controls; {report['numerical_failures']} numerical failures retained.",
        f"Saved spectra: {report['spectra_available']}; resolved fits: {report['spectra_resolved']}; measured responses: {report['responses_resolved']}.",
        'All intervals are descriptive and pointwise. Failed/unavailable rows remain in the tables; reported means and paired contrasts condition on measured values.',
        'The cap sweep uses original common-bank conditions and optionally the signed-mean response lower bound. It never alters frozen primary selections.',
        'Empirical variance is separate from fitted Fisher information. No full-Fisher determinant, generalized asymptotic exponent, or statistical indistinguishability is inferred.','',
        'At the largest information cap:']
    for floor in (False,True):
        item=[r for r in cap_path if r['with_response_floor']==floor][-1]
        lines.append(f"  response_floor={floor}: {item['selected_candidate_id']}; mean information={item['selected_mean_information']}; gain lower={item['selected_bank_gain_lower']}")
    lines+=['','Endpoint response/pullback contrasts (broad minus narrow):']
    for item in contrasts:
        if item['pair_kind']=='path_endpoints':
            comp=item['response_components']['delta_log_fitted_product']
            detail = (f"log product change {comp['estimate']}, interval {comp['interval']}"
                      if item['n_response_pairs'] else "response/pullback contrast unavailable")
            lines.append(f"  {item['first_control']} -> {item['second_control']}: {item['n_response_pairs']}/{item['n_planned']} paired responses; {detail}.")
    (output/'fisher_report.txt').write_text('\n'.join(lines)+'\n')
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root',type=Path,default=Path('results'))
    parser.add_argument('--phase',choices=('development','validation'),default='validation')
    parser.add_argument('--profile',choices=('smoke','full'),default='full')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--replicates',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=20261427)
    parser.add_argument('--dpi',type=int,default=600)
    args=parser.parse_args(argv)
    from rstlib.analysis.plot_navigation_front import load_validation,load_development,default_output
    bundle=(load_validation if args.phase=='validation' else load_development)(args.results_root,args.profile)
    output=args.output or default_output(args.results_root,args.phase,args.profile)/'fisher'
    report=analyze(bundle,output,replicates=args.replicates,seed=args.seed,dpi=args.dpi)
    print(json.dumps({k:report[k] for k in ('phase','n_operating_points','n_planned_networks','numerical_failures','spectra_resolved','responses_resolved')},indent=2))


if __name__=='__main__':
    main()
