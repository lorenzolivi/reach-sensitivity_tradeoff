"""Local exchange diagnostics on a fixed navigation control graph.

This is a pure analysis helper: it neither selects controls nor fits a reach
law. The primary horizon convention matches the archived mean-curve
interpolation. Nested resampling retains censored and unavailable outcomes as
bounds, including infinite bounds, rather than conditioning on successful
bootstrap draws. A separate, explicitly capped coordinate describes only the
measured lag range.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np


_EPS = 1e-12


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else "inf" if value == math.inf else "-inf" if value == -math.inf else float(value)
    return value


def _quantiles(values):
    """Order-statistic percentiles preserve infinite bounds without inf-inf."""
    values = np.asarray(values, float)
    if not values.size or np.isnan(values).any():
        return math.nan, math.nan
    return tuple(float(x) for x in np.quantile(values, [.025, .975], method="inverted_cdf"))


def _ratio(a, b):
    return float(a/b) if np.isfinite(a) and np.isfinite(b) and abs(b) > _EPS else math.nan


def _median_coordinate(lower, upper, sampled_lower, sampled_upper):
    """Original and resampled coordinate medians, retaining every planned seed.

    Coordinate bounds are already in the plotted log coordinates. Unknown
    observations remain [-inf, inf]; taking medians before inverse transforms
    avoids introducing a different even-sample median convention.
    """
    lo, hi = float(np.median(lower)), float(np.median(upper))
    identified = bool(np.isfinite([lo, hi]).all() and abs(hi-lo) <= _EPS)
    sampled_lo = np.median(sampled_lower, axis=1)
    sampled_hi = np.median(sampled_upper, axis=1)
    return dict(point=lo if identified else math.nan,
                point_lower=lo, point_upper=hi, point_identified=identified,
                lower=_quantiles(sampled_lo)[0], upper=_quantiles(sampled_hi)[1])


def _ratio_draw_bounds(lower, upper, denominator):
    lower, upper, denominator = np.broadcast_arrays(lower, upper, denominator)
    ok = np.isfinite(denominator) & (np.abs(denominator) > _EPS)
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = lower/denominator, upper/denominator
    return np.where(ok, np.minimum(a, b), -math.inf), np.where(ok, np.maximum(a, b), math.inf)


def _ratio_interval(lower, upper, denominator):
    dlow, dhigh = _quantiles(denominator)
    if not np.isfinite([dlow, dhigh]).all() or dlow <= _EPS and dhigh >= -_EPS:
        return -math.inf, math.inf
    a, b = _ratio_draw_bounds(lower, upper, denominator)
    return _quantiles(a)[0], _quantiles(b)[1]


def _horizons(taus, curves, threshold):
    """Vectorized archived interpolation plus explicit bounds in log(log H)."""
    curves = np.asarray(curves, float)
    shape = curves.shape[:-1]
    flat = curves.reshape((-1, len(taus)))
    valid = np.isfinite(flat).all(axis=1)
    passing = flat >= threshold
    failed = ~passing
    has_failure = failed.any(axis=1)
    first = np.argmax(failed, axis=1)
    left = valid & has_failure & (first == 0)
    right = valid & ~has_failure
    crossing = valid & has_failure & (first > 0)
    later = np.arange(len(taus))[None, :] > first[:, None]
    nonmonotone = valid & has_failure & (passing & later).any(axis=1)
    rows = np.arange(len(flat))
    before = np.maximum(first-1, 0)
    logtaus = np.log(taus)
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = ((flat[rows, before]-threshold)
                    / (flat[rows, before]-flat[rows, first]))
        crossing_logh = logtaus[before] + fraction*(logtaus[first]-logtaus[before])
        interpolated = np.log(crossing_logh)
    point = np.where(crossing & ~nonmonotone, interpolated, math.nan)
    # Nonmonotone curves have a prefix bracket but no archived point estimate.
    lower = np.full(len(flat), -math.inf)
    upper = np.full(len(flat), math.inf)
    lower[crossing] = np.log(logtaus[before[crossing]])
    upper[crossing] = np.log(logtaus[first[crossing]])
    identified = np.isfinite(point)
    lower[identified] = upper[identified] = point[identified]
    lower[right] = math.log(logtaus[-1])
    upper[left] = math.log(logtaus[0])
    # This secondary coordinate is a capped contiguous-prefix interpolation.
    restricted = np.where(crossing, interpolated, np.where(right, math.log(logtaus[-1]), math.nan))
    rlower, rupper = lower.copy(), np.minimum(upper, math.log(logtaus[-1]))
    finite_restricted = np.isfinite(restricted)
    rlower[finite_restricted] = rupper[finite_restricted] = restricted[finite_restricted]
    status = np.full(len(flat), "unavailable", object)
    status[left] = "left_censored"
    status[right] = "right_censored"
    status[crossing] = "interval"
    status[nonmonotone] = "nonmonotone"
    values = dict(point=point, lower=lower, upper=upper, restricted=restricted,
                  restricted_lower=rlower, restricted_upper=rupper, valid=valid,
                  left=left, right=right, nonmonotone=nonmonotone, status=status)
    return {key: value.reshape(shape) for key, value in values.items()}


def horizon_summary(taus, scores, threshold=.5):
    """Scalar public helper for tests and independent archive comparisons."""
    taus = np.asarray(taus, float)
    result = _horizons(taus, np.asarray(scores, float)[None, :], threshold)
    def inverse(value):
        return math.exp(math.exp(value)) if np.isfinite(value) else (1. if value == -math.inf else math.inf)
    return _clean(dict(status=result["status"][0], nonmonotone=result["nonmonotone"][0],
                       horizon=inverse(result["point"][0]) if np.isfinite(result["point"][0]) else None,
                       horizon_lower=inverse(result["lower"][0]), horizon_upper=inverse(result["upper"][0]),
                       log_reach=result["point"][0], log_reach_lower=result["lower"][0],
                       log_reach_upper=result["upper"][0]))


def _edges(controls, front):
    edges = []
    for axis, fixed, moving in (("diffusion", "kappa", "eta"), ("drift", "eta", "kappa")):
        paths = defaultdict(list)
        for row in controls:
            paths[row[fixed]].append(row)
        for value, rows in sorted(paths.items()):
            rows.sort(key=lambda row: (row[moving], row["control_id"]))
            for a, b in zip(rows, rows[1:]):
                edges.append(dict(first_control=a["control_id"], second_control=b["control_id"],
                                  path_axis=axis, fixed_control_value=value,
                                  front_pair=a["control_id"] in front and b["control_id"] in front))
    return edges


def analyze(records, front, window, *, replicates=2000, seed=901110, comparisons=None):
    """Analyze fixed control neighbors with paired seed/stream uncertainty.

    ``records`` are merged navigation bank records. All controls and the union
    of planned seed identifiers remain represented. Inputs must share the
    archived stream count, lag grid and threshold so shared stream indices
    preserve their paired input histories. A callable ``comparisons`` chooses
    edges from the control summaries before any edge is bootstrapped.
    Infinite output bounds are strings
    ``'-inf'``/``'inf'`` and unavailable scalar estimates are ``None``.
    """
    if isinstance(replicates, bool) or int(replicates) != replicates or replicates < 2:
        raise ValueError("replicates must be an integer of at least two")
    replicates = int(replicates)
    if len(window) != 2 or not 0 < window[0] < window[1]:
        raise ValueError("window must contain positive ordered time-scale endpoints")
    width = math.log(window[1]/window[0])
    floor = 12/width**2
    index, coordinates = {}, {}
    prototype = None
    for record in records:
        cid, sid = str(record["candidate_id"]), int(record["seed"])
        if (cid, sid) in index:
            raise ValueError(f"duplicate control/seed: {cid}/{sid}")
        index[cid, sid] = record
        coord = (_number(record.get("kappa_act")), _number(record.get("eta_G")))
        if not np.isfinite(coord).all() or min(coord) <= 0:
            raise ValueError("controls must have positive finite drift and diffusion")
        if cid in coordinates and coordinates[cid] != coord:
            raise ValueError(f"inconsistent coordinates for {cid}")
        coordinates[cid] = coord
        precision = record.get("reach_precision") or {}
        values = np.asarray(precision.get("replicate_scores", []), float)
        if values.size:
            taus = np.asarray(precision.get("taus", []), float)
            threshold = _number(precision.get("threshold"))
            if values.ndim != 2 or len(taus) != values.shape[1] or len(taus) < 2 or values.shape[0] < 2:
                raise ValueError("replicate scores must be streams by aligned time constants")
            if not np.isfinite(taus).all() or not (taus > 1).all() or not (np.diff(taus) > 0).all() or not np.isfinite(threshold):
                raise ValueError("time constants must be finite, increasing and above one")
            current = (taus, values.shape[0], threshold)
            if prototype is None:
                prototype = current
            elif not np.array_equal(taus, prototype[0]) or current[1:] != prototype[1:]:
                raise ValueError("paired analysis requires a common grid, stream count and threshold")
    if not coordinates or prototype is None:
        raise ValueError("at least one archived reach instrument is required")
    taus, nstreams, threshold = prototype
    seeds = sorted({sid for _, sid in index})
    n = len(seeds)
    rng = np.random.default_rng(seed)
    seed_picks = rng.integers(0, n, (replicates, n))
    stream_picks = rng.integers(0, nstreams, (replicates, n, nstreams))
    controls, prepared = [], {}
    for cid, (kappa, eta) in sorted(coordinates.items(), key=lambda x: (x[1], x[0])):
        beta, stability = np.full(n, math.nan), np.full(n, math.nan)
        scores = np.full((n, nstreams, len(taus)), math.nan)
        present = 0
        for j, sid in enumerate(seeds):
            row = index.get((cid, sid))
            if row is None:
                continue
            present += 1
            b, info = _number(row.get("beta_diagnostic")), _number(row.get("information_diagnostic"))
            # Later response training can fail after valid frozen-origin
            # measurements. Its status must not erase either objective.
            resolved = row.get("origin_numerical_resolved", row.get("numerical_resolved")) is True
            if resolved and np.isfinite([b, info]).all() and min(b, info) > 0:
                beta[j], stability[j] = b, 1/info
            if "kernel_numerical_resolved" in row:
                reach_resolved = row["kernel_numerical_resolved"] is True
            elif "kernel_measurement_status" in row:
                reach_resolved = row["kernel_measurement_status"] == "complete"
            else:
                reach_resolved = resolved  # historical records lack a separate reach flag
            if reach_resolved:
                array = np.asarray((row.get("reach_precision") or {}).get("replicate_scores", []), float)
                if array.size:
                    scores[j] = array
        point = _horizons(taus, scores.mean(axis=1), threshold)
        sampled_curves = scores[seed_picks[:, :, None], stream_picks].mean(axis=2)
        nested = _horizons(taus, sampled_curves, threshold)
        logb, logs = np.log(beta), np.log(stability)
        spectrum_ok = np.isfinite(logb) & np.isfinite(logs)
        row = dict(control_id=cid, kappa=kappa, eta=eta, n_planned=n, n_present=present,
                   n_spectrum=int(spectrum_ok.sum()), n_point_horizons=int(np.isfinite(point["point"]).sum()),
                   n_right_censored=int(point["right"].sum()), n_left_censored=int(point["left"].sum()),
                   n_nonmonotone=int(point["nonmonotone"].sum()), n_reach=int(point["valid"].sum()),
                   mean_beta=float(beta[spectrum_ok].mean()) if spectrum_ok.any() else math.nan,
                   mean_stability=float(stability[spectrum_ok].mean()) if spectrum_ok.any() else math.nan,
                   stability_floor=floor, on_registered_front=cid in front)
        row["mean_stability_headroom"] = row["mean_stability"]-floor
        row["mean_relative_headroom"] = (row["mean_stability"]-floor)/row["mean_stability"]
        # Display coordinates use all planned seeds, separately from the
        # paired exchange estimands below. Reuse the existing bootstrap draws
        # so this presentation extension does not change any contrast.
        stability_lower = np.where(np.isfinite(logs), logs, -math.inf)
        stability_upper = np.where(np.isfinite(logs), logs, math.inf)
        coordinates_summary = {
            "median_log_stability": _median_coordinate(
                stability_lower, stability_upper,
                stability_lower[seed_picks], stability_upper[seed_picks]),
            "median_log_reach": _median_coordinate(
                point["lower"], point["upper"], nested["lower"], nested["upper"]),
        }
        for prefix, summary in coordinates_summary.items():
            row[prefix] = summary["point"]
            row.update({prefix+"_"+key: value for key, value in summary.items() if key != "point"})
        controls.append(row)
        prepared[cid] = dict(beta=beta, stability=stability, logb=logb, logs=logs, point=point, nested=nested)
    contrasts, seed_pairs = [], []
    edges = _edges(controls, set(front)) if comparisons is None else comparisons
    if callable(edges):
        edges = edges(controls)
    for edge in edges:
        a, b = prepared[edge["first_control"]], prepared[edge["second_control"]]
        ap, bp = a["point"], b["point"]
        db, ds = b["logb"]-a["logb"], b["logs"]-a["logs"]
        dr = bp["point"]-ap["point"]
        restricted = bp["restricted"]-ap["restricted"]
        complete = np.isfinite(db) & np.isfinite(ds) & np.isfinite(dr)
        spectral = np.isfinite(db) & np.isfinite(ds)
        item = {**edge, "n_planned": n, "n_spectral_pairs": int(spectral.sum()),
                "n_complete_pairs": int(complete.sum()), "point_scope": "conditional_on_complete_mean_curve_pairs",
                "point_seed_ids": [sid for sid, ok in zip(seeds, complete) if ok],
                "reference_gamma_2": -.5, "reference_gamma_3": -1/3}
        pc = np.array([db[complete], ds[complete], dr[complete]]).T
        means = pc.mean(axis=0) if len(pc) else np.full(3, math.nan)
        item.update(point_delta_log_beta=means[0], point_delta_log_stability=means[1], point_delta_log_reach=means[2],
                    point_exchange=_ratio(means[2], means[1]), point_model_reference=_ratio(-means[0], means[1]),
                    point_r_H=_ratio(-means[2], means[0]), point_gamma_c=_ratio(means[1], means[0]))
        if len(pc):
            picks = rng.integers(0, len(pc), (replicates, len(pc)))
            draws = pc[picks].mean(axis=1)
            for name, num, den in (("point_exchange", draws[:, 2], draws[:, 1]),
                                   ("point_model_reference", -draws[:, 0], draws[:, 1]),
                                   ("point_r_H", -draws[:, 2], draws[:, 0]),
                                   ("point_gamma_c", draws[:, 1], draws[:, 0])):
                item[name+"_lower"], item[name+"_upper"] = _ratio_interval(num, num, den)
        else:
            for name in ("point_exchange", "point_model_reference", "point_r_H", "point_gamma_c"):
                item[name+"_lower"], item[name+"_upper"] = -math.inf, math.inf
        # A separate reference keeps the full available spectral cohort,
        # avoiding a comparison of all-planned reach bounds to a reach-selected
        # complete-case reference. Counts and scope remain explicit if a
        # spectrum itself is unavailable.
        spectral_values = np.array([db[spectral], ds[spectral]]).T
        sm = spectral_values.mean(axis=0) if len(spectral_values) else np.full(2, math.nan)
        item.update(allpairs_model_reference=_ratio(-sm[0], sm[1]),
                    allpairs_gamma_c=_ratio(sm[1], sm[0]),
                    allpairs_spectral_scope="all_available_spectral_pairs_independent_of_reach_resolution")
        if len(spectral_values):
            si = rng.integers(0, len(spectral_values), (replicates, len(spectral_values)))
            sd = spectral_values[si].mean(axis=1)
            for name, numerator, denominator in (("allpairs_model_reference", -sd[:, 0], sd[:, 1]),
                                                 ("allpairs_gamma_c", sd[:, 1], sd[:, 0])):
                item[name+"_lower"], item[name+"_upper"] = _ratio_interval(numerator, numerator, denominator)
        else:
            for name in ("allpairs_model_reference", "allpairs_gamma_c"):
                item[name+"_lower"], item[name+"_upper"] = -math.inf, math.inf
        dsdraw, dbdraw = ds[seed_picks].mean(axis=1), db[seed_picks].mean(axis=1)
        for name, values, draws in (("delta_log_stability", ds, dsdraw), ("delta_log_beta", db, dbdraw)):
            item[name] = float(values.mean())
            item[name+"_lower"], item[name+"_upper"] = _quantiles(draws)
        dl, du = item["delta_log_stability_lower"], item["delta_log_stability_upper"]
        item["denominator_interval_contains_zero"] = (not np.isfinite([dl, du]).all() or dl <= _EPS and du >= -_EPS)
        an, bn = a["nested"], b["nested"]
        lower = (bn["lower"]-an["upper"]).mean(axis=1)
        upper = (bn["upper"]-an["lower"]).mean(axis=1)
        item["nested_delta_log_reach_lower"] = _quantiles(lower)[0]
        item["nested_delta_log_reach_upper"] = _quantiles(upper)[1]
        # This residual tests the retained unbounded reach proxy directly,
        # without division by a compressed/uncertain stability coordinate.
        proxy_lower = np.where(np.isfinite(dbdraw), lower+dbdraw, -math.inf)
        proxy_upper = np.where(np.isfinite(dbdraw), upper+dbdraw, math.inf)
        item["nested_proxy_residual_lower"] = _quantiles(proxy_lower)[0]
        item["nested_proxy_residual_upper"] = _quantiles(proxy_upper)[1]
        lo, hi = _ratio_interval(lower, upper, dsdraw)
        item.update(nested_exchange_lower=lo, nested_exchange_upper=hi,
                    nested_exchange_status="finite_interval" if np.isfinite([lo, hi]).all() else "unbounded",
                    nested_point_resolved_fraction=float((np.isfinite(an["point"]) & np.isfinite(bn["point"]) & np.isfinite(ds[seed_picks])).all(axis=1).mean()),
                    nested_censored_fraction=float((an["left"] | an["right"] | bn["left"] | bn["right"]).any(axis=1).mean()),
                    nested_nonmonotone_fraction=float((an["nonmonotone"] | bn["nonmonotone"]).any(axis=1).mean()),
                    nested_unavailable_fraction=float((~an["valid"] | ~bn["valid"] | ~np.isfinite(ds[seed_picks])).any(axis=1).mean()))
        # Exploratory robustness: median of individual local costs, a different
        # estimand from the primary ratio of mean increments. Monotonicity of
        # the median propagates all planned interval-valued costs exactly.
        per_lower, per_upper = _ratio_draw_bounds(bp["lower"]-ap["upper"], bp["upper"]-ap["lower"], ds)
        median_lower, median_upper = float(np.median(per_lower)), float(np.median(per_upper))
        median_identified = (np.isfinite([median_lower, median_upper]).all()
                             and abs(median_upper-median_lower) <= _EPS)
        item.update(median_per_seed_exchange=median_lower if median_identified else math.nan,
                    median_mean_curve_point_lower=median_lower, median_mean_curve_point_upper=median_upper,
                    median_mean_curve_point_identified=median_identified,
                    median_scope="exploratory_typical_network_cost_not_ratio_of_mean_increments")
        per_nested_lower, per_nested_upper = _ratio_draw_bounds(
            bn["lower"]-an["upper"], bn["upper"]-an["lower"], ds[seed_picks])
        median_nested_lower, median_nested_upper = np.median(per_nested_lower, axis=1), np.median(per_nested_upper, axis=1)
        ml, mu = _quantiles(median_nested_lower)[0], _quantiles(median_nested_upper)[1]
        item.update(nested_median_exchange_lower=ml, nested_median_exchange_upper=mu,
                    nested_median_exchange_status="finite_interval" if np.isfinite([ml, mu]).all() else "unbounded")
        # Missing or zero per-seed denominators remain unknown references;
        # they are not removed before taking the median or its uncertainty.
        known_model = np.isfinite(db) & np.isfinite(ds) & (np.abs(ds) > _EPS)
        with np.errstate(divide="ignore", invalid="ignore"):
            model = -db/ds
        model_lower, model_upper = np.where(known_model, model, -math.inf), np.where(known_model, model, math.inf)
        mrl, mru = float(np.median(model_lower)), float(np.median(model_upper))
        item["median_model_reference"] = mrl if np.isfinite([mrl, mru]).all() and abs(mru-mrl) <= _EPS else math.nan
        item["median_model_reference_lower"] = _quantiles(np.median(model_lower[seed_picks], axis=1))[0]
        item["median_model_reference_upper"] = _quantiles(np.median(model_upper[seed_picks], axis=1))[1]
        rlower = (bn["restricted_lower"]-an["restricted_upper"]).mean(axis=1)
        rupper = (bn["restricted_upper"]-an["restricted_lower"]).mean(axis=1)
        item["restricted_exchange"] = _ratio(float(restricted.mean()), float(ds.mean()))
        item["restricted_exchange_lower"], item["restricted_exchange_upper"] = _ratio_interval(rlower, rupper, dsdraw)
        item["restricted_capped_seed_count"] = int((ap["right"] | bp["right"]).sum())
        item["restricted_scope"] = "secondary_grid_capped_contiguous_prefix_not_uncensored_exchange"
        contrasts.append(item)
        for j, sid in enumerate(seeds):
            pair = {**edge, "seed": sid, "planned": True,
                    "first_present": (edge["first_control"], sid) in index,
                    "second_present": (edge["second_control"], sid) in index,
                    "point_complete": bool(complete[j]), "spectrum_available": bool(spectral[j]),
                    "delta_log_beta": db[j], "delta_log_stability": ds[j], "delta_log_reach": dr[j],
                    "delta_log_reach_lower": bp["lower"][j]-ap["upper"][j],
                    "delta_log_reach_upper": bp["upper"][j]-ap["lower"][j]}
            for label, values, horizon in (("first", a, ap), ("second", b, bp)):
                pair[label+"_beta"] = values["beta"][j]
                pair[label+"_stability"] = values["stability"][j]
                pair[label+"_horizon_status"] = horizon["status"][j]
                pair[label+"_log_reach"] = horizon["point"][j]
                pair[label+"_log_reach_lower"] = horizon["lower"][j]
                pair[label+"_log_reach_upper"] = horizon["upper"][j]
            seed_pairs.append(pair)
    metadata = dict(planned_seed_ids=seeds, n_controls=len(controls), n_edges=len(contrasts),
                    n_diffusion_edges=sum(e["path_axis"] == "diffusion" for e in contrasts),
                    n_drift_edges=sum(e["path_axis"] == "drift" for e in contrasts),
                    n_front_edges=sum(e["front_pair"] for e in contrasts),
                    window=list(window), stability_floor=floor, taus=taus, threshold=threshold,
                    n_streams=nstreams, bootstrap_replicates=replicates, bootstrap_seed=seed,
                    graph=("adjacent increasing diffusion at fixed drift and adjacent increasing drift at fixed diffusion; no outcome selection"
                           if comparisons is None else "explicit directed comparisons supplied by the analysis protocol"),
                    primary_horizon="archived linear-score/log-lag crossing only when no later passing lag; nonmonotone prefixes retain grid brackets",
                    bootstrap="global whole-seed draws; whole evaluation-stream indices shared across all controls and lags per sampled seed occurrence",
                    uncertainty_scope="training-seed and available test-stream variation conditional on the saved fitted readouts; excludes readout-fitting variation",
                    bounds="all sampled planned seeds retained; censored/unavailable horizon bounds propagated into each resample; infinities never discarded",
                    percentile_method="2.5/97.5 percentiles of lower/upper bounds, inverse empirical CDF preserves infinity",
                    restricted_coordinate="secondary H_capped=min(H_prefix,tau_grid_max); includes first-crossing interpolation for nonmonotone curves; not uncensored H",
                    median_robustness="exploratory typical-network local cost: median of per-seed exchange ratios, distinct from the ratio of mean increments; all planned censored or undefined costs remain bounds",
                    coordinate_medians="all-planned medians in log stability and log(log horizon), computed before inverse transformation; pointwise seed/stream bounds; distinct from median paired exchange ratios",
                    interpretation="finite neighboring-control secants; only marked front edges are Pareto comparisons; weak/censored differences do not establish a plateau",
                    infinity_encoding="strings -inf and inf; unavailable scalar estimates are null")
    return _clean(dict(controls=controls, contrasts=contrasts, seed_pairs=seed_pairs, metadata=metadata))
