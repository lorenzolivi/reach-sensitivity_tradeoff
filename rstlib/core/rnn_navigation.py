"""Prospective physical-chart navigation contract (NumPy only).

No training, selection on validation data, or canonical-law adequacy assumption
occurs here. New reach requests concern measured prefixes; a maximum horizon
remains descriptive and is never midpoint-imputed. Unavailable records stay
in the planned seed-by-candidate bank. The two-direction finite-time response
norm is a chart-specific proxy, not the full five-control gradient.
"""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy

import numpy as np

from rstlib.core.rnn_response import probability_interval

CONTRACT = "physical_two_control_frozen_requirement_navigation_v4"
REQUIREMENT_KINDS = ("comfortable", "near_envelope", "infeasible", "interior")
FIBER_CATEGORICAL_CONTRACT = "categorical_requested_prefix"


def navigation_config(**overrides):
    """Declared defaults; numerical requirements must come from reviewed development."""
    cfg = dict(confidence=.95, bootstrap_replicates=2000, bootstrap_seed=73453,
               gain_floor=.04, beta_floor=.02, beta_max=.8, task_min_score=.5,
               task_retention_margin=.05, positive_accuracy_threshold=.5,
               negative_accuracy_threshold=.5, alpha=.05,
               prediction_relative_slack=.02, near_envelope_max_relative_slack=.15,
               planning_positive_accuracy=.8, planning_negative_accuracy=.8,
               minimum_joint_power=.8, minimum_resolved_fraction=.9,
               validation_seed_count=24, coordinate_scale=[1., 1.],
               fiber_beta_equivalence_margin=.02, fiber_reach_loss_margin=.01,
               fiber_stability_relative_loss_margin=.02, minimum_informative_fibers=1,
               stability_source="fitted_truncated_pareto_scalar")
    unknown = set(overrides)-set(cfg)
    if unknown:
        raise ValueError(f"unknown navigation settings: {sorted(unknown)}")
    cfg.update(overrides)
    numeric = [value for key, value in cfg.items() if key not in ("coordinate_scale", "stability_source")]
    if (any(not isinstance(v, (int, float, np.number)) or not np.isfinite(v) for v in numeric)
            or not 0 < cfg["confidence"] < 1 or not 0 < cfg["alpha"] < 1
            or not 0 <= cfg["beta_floor"] < cfg["beta_max"]
            or cfg["gain_floor"] <= 0 or cfg["task_retention_margin"] < 0
            or not 0 < cfg["prediction_relative_slack"] < cfg["near_envelope_max_relative_slack"]
            or any(not 0 < cfg[k] <= 1 for k in ("planning_positive_accuracy", "planning_negative_accuracy"))
            or not 0 < cfg["minimum_joint_power"] < 1
            or cfg["validation_seed_count"] < 24
            or int(cfg["validation_seed_count"]) != cfg["validation_seed_count"]
            or cfg["fiber_beta_equivalence_margin"] <= 0
            or cfg["fiber_reach_loss_margin"] < 0
            or not 0 <= cfg["fiber_stability_relative_loss_margin"] < 1
            or cfg["minimum_informative_fibers"] not in (0, 1, 2, 3)
            or cfg["minimum_resolved_fraction"] != .9
            or cfg["positive_accuracy_threshold"] != .5 or cfg["negative_accuracy_threshold"] != .5
            or cfg["bootstrap_replicates"] < 200
            or int(cfg["bootstrap_replicates"]) != cfg["bootstrap_replicates"]
            or int(cfg["bootstrap_seed"]) != cfg["bootstrap_seed"]
            or cfg["bootstrap_seed"] < 0
            or list(cfg["coordinate_scale"]) != [1., 1.]
            or cfg["stability_source"] != "fitted_truncated_pareto_scalar"
            or any(not 0 < cfg[k] < 1 for k in
                   ("positive_accuracy_threshold", "negative_accuracy_threshold"))):
        raise ValueError("invalid navigation protocol settings")
    cfg["validation_seed_count"] = int(cfg["validation_seed_count"])
    return cfg


def _finite(value):
    return value is not None and isinstance(value, (int, float, np.number)) and np.isfinite(value)


def _canonical(value):
    """JSON-normalize, rejecting NaN/Infinity so missingness must be explicit."""
    def default(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"not a JSON value: {type(item).__name__}")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=default)


def content_hash(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def log_control_coordinates(kappa_act, eta_G, kappa_reference=1., eta_reference=.009):
    values = [kappa_act, eta_G, kappa_reference, eta_reference]
    if not all(_finite(x) and x > 0 for x in values):
        raise ValueError("physical controls and reference controls must be positive and finite")
    return [math.log(kappa_act/kappa_reference), math.log(eta_G/eta_reference)]


def physical_chart(kappas, etas, kappa_reference=1., eta_reference=.009):
    """Cartesian chart; ``interior`` describes physical-grid geometry only.

    The navigation requirement uses objective-space interior, not this flag.
    """
    kappas, etas = list(kappas), list(etas)
    if (len(kappas) < 3 or len(etas) < 3
            or any(a >= b for axis in (kappas, etas) for a, b in zip(axis, axis[1:]))):
        raise ValueError("a navigation chart needs at least three increasing values on each axis")
    return [dict(candidate_id=f"k{i:03d}_e{j:03d}", kappa_act=float(k), eta_G=float(e),
                 kappa_index=i, eta_index=j,
                 log_coordinates=log_control_coordinates(k, e, kappa_reference, eta_reference),
                 interior=bool(0 < i < len(kappas)-1 and 0 < j < len(etas)-1))
            for i, k in enumerate(kappas) for j, e in enumerate(etas)]


def planned_training_budget(candidate_count=21, development_seed_count=10,
                            validation_seed_count=24, origin_updates=1864,
                            response_updates=800, response_branches=5,
                            exp1_completed_updates=1761633,
                            validation_response_candidate_count=None):
    """Training upper bound; forward-only probes and development revisions are additional work."""
    counts = [candidate_count, development_seed_count, validation_seed_count,
              origin_updates, response_updates, response_branches]
    if any(int(x) != x or x < 1 for x in counts) or exp1_completed_updates <= 0:
        raise ValueError("invalid training budget counts")
    response_candidates = candidate_count if validation_response_candidate_count is None else validation_response_candidate_count
    if int(response_candidates) != response_candidates or not 0 <= response_candidates <= candidate_count:
        raise ValueError("invalid validation response-candidate count")
    per_origin = origin_updates+response_updates*response_branches
    dev = candidate_count*development_seed_count*per_origin
    val_origin = candidate_count*validation_seed_count*origin_updates
    val_response = response_candidates*validation_seed_count*response_updates*response_branches
    val = val_origin+val_response
    return dict(candidate_count=candidate_count, development_seed_count=development_seed_count,
                validation_seed_count=validation_seed_count, updates_per_seed_candidate=per_origin,
                validation_response_candidate_count=response_candidates,
                validation_origin_updates=val_origin, validation_response_updates=val_response,
                validation_full_response_upper_bound=candidate_count*validation_seed_count*per_origin,
                development_updates=dev, validation_updates=val, total_updates=dev+val,
                exp1_completed_updates=exp1_completed_updates,
                ratio_to_exp1=(dev+val)/exp1_completed_updates,
                scope="reserved optimizer updates; no training executed; excludes forward-only probes and chart revisions")


def _conjunction(values):
    values = list(values)
    return False if any(v is False for v in values) else None if any(v is None for v in values) else True


def _truth(value):
    return bool(value) if isinstance(value, (bool, np.bool_)) else None


def horizon_log_bounds(horizon):
    """Transform censoring bounds to log H; None is an open/unavailable bound."""
    if not isinstance(horizon, dict):
        return [None, None]
    status = horizon.get("status")
    lower, upper = horizon.get("lower"), horizon.get("upper")
    if status not in ("interval", "left_censored", "right_censored", "exact"):
        return [None, None]
    if ((status in ("interval", "right_censored", "exact") and not (_finite(lower) and lower > 0))
            or (status in ("interval", "left_censored", "exact") and not (_finite(upper) and upper > 0))
            or (status == "interval" and lower >= upper)
            or (status == "exact" and lower != upper)):
        raise ValueError("invalid horizon censoring bounds")
    return [math.log(lower) if status != "left_censored" else None,
            math.log(upper) if status != "right_censored" else None]


def _prefix_rows(record):
    """Validate the measured-grid endpoint; maximum-horizon censoring is separate."""
    prefix = record.get("reach_prefix")
    if prefix is None:
        return None
    rows = prefix.get("scores", [])
    if prefix.get("threshold") != .5 or not rows:
        raise ValueError("measured-prefix records require threshold .5 and a nonempty score grid")
    previous = 0.
    for row in rows:
        interval = row.get("simultaneous_interval", [])
        if (not _finite(row.get("tau")) or row["tau"] <= previous
                or not _finite(row.get("mean")) or len(interval) != 2
                or not all(_finite(value) for value in interval) or interval[0] > interval[1]):
            raise ValueError("invalid measured-prefix score grid or uncertainty interval")
        previous = row["tau"]
    return rows


def _requested_prefix(rows, horizon):
    if not any(row["tau"] == horizon for row in rows):
        raise ValueError("requested horizon must be a measured prefix grid point")
    return [row for row in rows if row["tau"] <= horizon]


def _prefix_reach_outcome(record, requirement):
    rows = _prefix_rows(record)
    if rows is None:
        return None
    selected = _requested_prefix(rows, requirement["minimum_horizon"])
    return _conjunction(_bound_gate(row["simultaneous_interval"], .5) for row in selected)


def directional_gain(record):
    values = [record.get("gain_kappa"), record.get("gain_eta")]
    return float(np.linalg.norm(values)) if all(_finite(v) for v in values) else None


def _fitted_measurement_trusted(record):
    return (_truth(record.get("origin_numerical_resolved", record.get("numerical_resolved"))) is True
            and _truth(record.get("optimizer_state_complete")) is True)


def _response_measurement_trusted(record):
    return (_fitted_measurement_trusted(record)
            and _truth(record.get("response_numerical_resolved", record.get("numerical_resolved"))) is True)


def _fitted_value(record, key):
    return record.get(key) if _fitted_measurement_trusted(record) else None


def _task_retained(record, cfg):
    origin = record.get("origin_task_score")
    central = record.get("central_task_score")
    measured = (bool(central >= max(cfg["task_min_score"], origin-cfg["task_retention_margin"]))
                if _finite(origin) and _finite(central) else None)
    if "task_retention_passed" in record:
        declared = _truth(record["task_retention_passed"])
        return _conjunction([declared, measured])
    return measured


def _retention_summary(rows, cfg):
    labels = [_task_retained(row, cfg) for row in rows]
    n, yes, unknown = len(labels), sum(v is True for v in labels), sum(v is None for v in labels)
    return dict(n_planned=n, retained=yes, violated=sum(v is False for v in labels), unresolved=unknown,
                retention_bounds=[yes/n, (yes+unknown)/n],
                confidence_interval=probability_interval(yes, unknown, n, cfg["confidence"]))


def record_admissibility(record, cfg=None):
    """Origin-only endpoint; gain is a bank property, retention a response diagnostic."""
    cfg = navigation_config(**(cfg or {}))
    if record and record.get("information_source") != cfg["stability_source"]:
        raise ValueError("stability coordinate must use declared fitted scalar information")
    beta, task = _fitted_value(record, "beta"), record.get("task_score")
    origin_task = record.get("origin_task_score")
    states = [bool(cfg["beta_floor"] < beta <= cfg["beta_max"]) if _finite(beta) else None,
              bool(task >= cfg["task_min_score"]) if _finite(task) else None,
              bool(origin_task >= cfg["task_min_score"]) if _finite(origin_task) else None,
              _truth(record.get("stationary")),
              _truth(record.get("support_valid")), True if _fitted_measurement_trusted(record) else None]
    # Numerical failure describes missing measurements; it is not itself an
    # observed violation of a dynamical requirement.
    return _conjunction(states)


def _common_admissibility(record, cfg):
    """Measurement/task conditions, without the band's upper margin or gain floor."""
    if record and record.get("information_source") != cfg["stability_source"]:
        raise ValueError("stability coordinate must use declared fitted scalar information")
    beta = _fitted_value(record, "beta")
    task, origin = record.get("task_score"), record.get("origin_task_score")
    return _conjunction([bool(beta > cfg["beta_floor"]) if _finite(beta) else None,
                         bool(task >= cfg["task_min_score"]) if _finite(task) else None,
                         bool(origin >= cfg["task_min_score"]) if _finite(origin) else None,
                         _truth(record.get("stationary")),
                         _truth(record.get("support_valid")), True if _fitted_measurement_trusted(record) else None])


def _band_constraints(record, cfg):
    beta = _fitted_value(record, "beta")
    return bool(beta <= cfg["beta_max"]) if _finite(beta) else None


def requirement_outcome(record, requirement, cfg=None, *, include_band=True):
    """Same-network requirement attainment, with censoring retained explicitly."""
    cfg = navigation_config(**(cfg or {}))
    admissible = record_admissibility(record, cfg) if include_band else _common_admissibility(record, cfg)
    return _conjunction([admissible, _reach_stability_outcome(record, requirement)])


def _reach_stability_outcome(record, requirement):
    info = _fitted_value(record, "information")
    stability = (bool(1/info >= requirement["minimum_stability"])
                 if _finite(info) and info > 0 else None)
    if record.get("reach_prefix") is not None:
        return _conjunction([stability, _prefix_reach_outcome(record, requirement)])
    low, high = horizon_log_bounds(record.get("horizon"))
    target = math.log(requirement["minimum_horizon"])
    horizon = record.get("horizon") or {}
    reach = (True if low is not None and low >= target else
             False if high is not None and (high < target or
                       (high == target and horizon.get("status") != "exact")) else None)
    return _conjunction([stability, reach])


def _records_by_key(records, candidates, seeds, complete):
    ids = [c["candidate_id"] for c in candidates]
    if len(ids) != len(set(ids)) or len(seeds) != len(set(seeds)):
        raise ValueError("duplicate candidate or planned seed")
    allowed = {(seed, key) for seed in seeds for key in ids}
    indexed = {}
    for row in records:
        key = (row.get("seed"), row.get("candidate_id"))
        if key not in allowed or key in indexed:
            raise ValueError("unexpected or duplicate seed/candidate record")
        _canonical(row)
        indexed[key] = row
    if complete and set(indexed) != allowed:
        raise ValueError("development bank incomplete: archive unavailable records explicitly")
    return indexed


def _quantile(values, probability, upper=False):
    # Order statistics remain well defined when a censoring bound is infinite.
    values = np.sort(np.asarray(values, dtype=float))
    offset = probability*(len(values)-1)
    result = values[int(math.ceil(offset) if upper else math.floor(offset))]
    return float(result) if np.isfinite(result) else None


def _summary_bounds(bounds, bootstrap_indices, predictive_indices, confidence, resolved=None):
    """Conditional intervals with common whole-seed bootstrap weights.

    Missing origin measurements have zero weight for every origin coordinate of
    that candidate. Censoring is different: an observed open bound stays open.
    The global draws are shared across candidates; candidates are never resampled
    independently, even when their resolved subsets differ.
    """
    low = np.asarray([-np.inf if a is None else a for a, _ in bounds], float)
    high = np.asarray([np.inf if b is None else b for _, b in bounds], float)
    mask = np.ones(len(bounds), bool) if resolved is None else np.asarray(resolved, bool)
    tail = (1-confidence)/2
    if not mask.any():
        return dict(mean_interval=[None, None], mean_confidence_interval=[None, None],
                    new_seed_prediction_interval=[None, None], n_resolved=0,
                    empty_bootstrap_replicates=len(bootstrap_indices),
                    conditional_on="resolved same-network origin measurements")
    boot_mask = mask[bootstrap_indices]
    counts = boot_mask.sum(axis=1)
    means = []
    for values, absent in ((low, -np.inf), (high, np.inf)):
        weighted = np.where(boot_mask, values[bootstrap_indices], 0.)
        mean = np.divide(weighted.sum(axis=1), counts, out=np.full(len(counts), absent), where=counts > 0)
        means.append(mean)
    predictive = predictive_indices[mask[predictive_indices]]
    return dict(mean_interval=[float(low[mask].mean()) if np.isfinite(low[mask]).all() else None,
                               float(high[mask].mean()) if np.isfinite(high[mask]).all() else None],
                mean_confidence_interval=[_quantile(means[0], tail), _quantile(means[1], 1-tail, True)],
                new_seed_prediction_interval=[_quantile(low[predictive], tail) if len(predictive) else None,
                                              _quantile(high[predictive], 1-tail, True) if len(predictive) else None],
                n_resolved=int(mask.sum()), empty_bootstrap_replicates=int((counts == 0).sum()),
                conditional_on="resolved same-network origin measurements")


def _scalar_bounds(value):
    return [float(value), float(value)] if _finite(value) else [None, None]


def _aggregate_boolean(values):
    # A known violation is retained even when another component is unavailable.
    values = list(values)
    return False if any(v is False for v in values) else True if values and all(v is True for v in values) else None


def _origin_measurement_resolved(record):
    """Availability only: observed poor values and false conditions still count."""
    horizon = horizon_log_bounds(record.get("horizon"))
    return bool(_fitted_measurement_trusted(record)
                and all(_finite(record.get(key)) for key in ("beta", "information", "task_score", "origin_task_score"))
                and record["information"] > 0
                and _truth(record.get("stationary")) is not None
                and _truth(record.get("support_valid")) is not None
                and (_prefix_rows(record) is not None or horizon != [None, None]))


def _resolution_summary(rows, resolved, cfg):
    resolved = np.asarray(resolved, bool)
    return dict(n_planned=len(rows), n_resolved=int(resolved.sum()),
                n_unresolved=int((~resolved).sum()), resolved_fraction=float(resolved.mean()),
                minimum_resolved_fraction=cfg["minimum_resolved_fraction"],
                minimum_resolved_count=int(math.ceil(cfg["minimum_resolved_fraction"]*len(rows))),
                usable=bool(resolved.sum() >= math.ceil(cfg["minimum_resolved_fraction"]*len(rows))),
                fully_resolved=bool(resolved.all()),
                resolved_seed_ids=[r.get("seed") for r, ok in zip(rows, resolved) if ok],
                unresolved_seed_ids=[r.get("seed") for r, ok in zip(rows, resolved) if not ok],
                estimation_scope="conditional on resolved planned observations; all attempted seeds remain archived; no replacement")


def _bound_gate(interval, minimum=None, maximum=None, strict_minimum=False):
    low, high = interval
    if maximum is not None and low is not None and low > maximum:
        return False
    if minimum is not None and high is not None and (high <= minimum if strict_minimum else high < minimum):
        return False
    lower_ok = minimum is None or (low is not None and (low > minimum if strict_minimum else low >= minimum))
    upper_ok = maximum is None or (high is not None and high <= maximum)
    return True if lower_ok and upper_ok else None


def _bank_gain(rows, indices, cfg):
    """Conditional signed-vector estimate, with every planned seed accounted for."""
    vectors = np.asarray([[r.get("gain_kappa"), r.get("gain_eta")]
                          if _response_measurement_trusted(r) else [None, None]
                          for r in rows], float)
    resolved = np.isfinite(vectors).all(axis=1)
    result = _resolution_summary(rows, resolved, cfg)
    result.update(mean_directional_vector=None, norm_of_mean_vector=None,
                  mean_vector_norm_confidence_interval=[None, None], verified=None,
                  bootstrap_vector_radius=None, empty_bootstrap_replicates=0,
                  interval_method="paired planned-seed bootstrap weights, normalized over each candidate's jointly resolved response vectors; confidence ball for the conditional signed mean; approximate pointwise coverage")
    if resolved.any():
        mean_vector = vectors[resolved].mean(axis=0)
        mean_norm = float(np.linalg.norm(mean_vector))
        mask = resolved[indices]
        counts = mask.sum(axis=1)
        weighted = np.where(mask[:, :, None], vectors[indices], 0.)
        boot_means = np.divide(weighted.sum(axis=1), counts[:, None],
                               out=np.zeros((len(indices), 2)), where=counts[:, None] > 0)
        deviations = np.linalg.norm(boot_means-mean_vector, axis=1)
        deviations[counts == 0] = np.inf
        radius = _quantile(deviations, cfg["confidence"], True)
        bounds = [max(0., mean_norm-radius), mean_norm+radius] if radius is not None else [None, None]
        result.update(mean_directional_vector=mean_vector.tolist(), norm_of_mean_vector=mean_norm,
                      bootstrap_vector_radius=radius, mean_vector_norm_confidence_interval=bounds,
                      empty_bootstrap_replicates=int((counts == 0).sum()),
                      verified=_bound_gate(bounds, cfg["gain_floor"]) if result["usable"] else None)
    return result


def summarize_development(records, candidates, development_seeds, cfg=None):
    """Paired whole-seed bootstrap: one index bank is shared by every grid point.

    Mean confidence intervals and empirical new-seed prediction intervals are
    distinct. The latter resample a whole seed from each bootstrap bank, retaining
    seed variation rather than replacing it by the bootstrap mean variation.
    Neither is a finite-sample predictive coverage guarantee.
    """
    cfg = navigation_config(**(cfg or {}))
    records = list(records)
    seeds = list(development_seeds)
    if len(seeds) < 3:
        raise ValueError("at least three independent development seeds required")
    indexed = _records_by_key(records, candidates, seeds, complete=True)
    prefix_records = [row for row in records if row.get("reach_prefix") is not None]
    prefix_grid = ([row["tau"] for row in _prefix_rows(prefix_records[0])] if prefix_records else None)
    if prefix_grid is not None:
        for row in records:
            measured = _prefix_rows(row)
            if measured is not None and [point["tau"] for point in measured] != prefix_grid:
                raise ValueError("development measured-prefix grids must agree across the bank")
            if (measured is None and horizon_log_bounds(row.get("horizon")) != [None, None]):
                raise ValueError("cannot mix legacy horizon and measured-prefix records in one development bank")
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    indices = rng.integers(0, len(seeds), (cfg["bootstrap_replicates"], len(seeds)))
    predictive = indices[np.arange(len(indices)), rng.integers(0, len(seeds), len(indices))]
    summaries = []
    for candidate in candidates:
        rows = [indexed[(seed, candidate["candidate_id"])] for seed in seeds]
        if any(r.get("information_source") != cfg["stability_source"] for r in rows):
            raise ValueError("development record has undeclared stability information source")
        resolved = np.asarray([_origin_measurement_resolved(r) for r in rows], bool)
        resolution = _resolution_summary(rows, resolved, cfg)
        resolved_rows = [r for r, ok in zip(rows, resolved) if ok]
        metrics = {}
        quantities = dict(reach=[horizon_log_bounds(r.get("horizon")) for r in rows],
                          information=[_scalar_bounds(_fitted_value(r, "information")) for r in rows],
                          stability=[_scalar_bounds(1/r["information"] if
                                     _finite(_fitted_value(r, "information")) and r["information"] > 0 else None) for r in rows],
                          beta=[_scalar_bounds(_fitted_value(r, "beta")) for r in rows],
                          task=[_scalar_bounds(r.get("task_score")) for r in rows])
        for name, values in quantities.items():
            metrics[name] = _summary_bounds(values, indices, predictive, cfg["confidence"], resolved)
        prefix_summary = None
        if prefix_grid is not None:
            prefix_summary = dict(threshold=.5, scores=[])
            for position, tau in enumerate(prefix_grid):
                values = [(r["reach_prefix"]["scores"][position]["simultaneous_interval"]
                           if r.get("reach_prefix") is not None else [None, None]) for r in rows]
                prefix_summary["scores"].append(dict(tau=tau,
                    **_summary_bounds(values, indices, predictive, cfg["confidence"], resolved)))
            prefix_summary["scope"] = ("whole-seed bounds for the conditional evaluation-stream interval of the declared readout score; "
                "requests concern all measured lags through the requested grid point, not an interpolated maximum horizon")
        gain = _bank_gain(rows, indices, cfg)
        # A resolved violation is retained, including in a partially missing
        # record. Missing conditions on other rows do not erase that evidence.
        observed_violation = any(record_admissibility(r, cfg) is False for r in rows)
        common_violation = any(_common_admissibility(r, cfg) is False for r in rows)
        common_states = [_bound_gate(metrics["beta"]["new_seed_prediction_interval"], cfg["beta_floor"], strict_minimum=True),
                         _bound_gate(metrics["task"]["new_seed_prediction_interval"], cfg["task_min_score"]),
                         _aggregate_boolean(_truth(r.get("stationary")) for r in resolved_rows),
                         _aggregate_boolean(_truth(r.get("support_valid")) for r in resolved_rows),
                         _aggregate_boolean(bool(r["origin_task_score"] >= cfg["task_min_score"]) for r in resolved_rows)]
        common = (False if common_violation else _conjunction(common_states)) if resolution["usable"] else None
        origin_states = [*common_states,
                         _bound_gate(metrics["beta"]["new_seed_prediction_interval"], maximum=cfg["beta_max"])]
        origin = (False if observed_violation else _conjunction(origin_states)) if resolution["usable"] else None
        states = [origin, gain["verified"]]
        summaries.append(dict(candidate_id=candidate["candidate_id"], metrics=metrics, gain=gain,
                              reach_prefix=prefix_summary,
                              origin_resolution=resolution,
                              fully_resolved_bank=bool(resolution["fully_resolved"] and gain["fully_resolved"]),
                              response_task_retention=_retention_summary(rows, cfg),
                              admissible=_conjunction(states), constraint_states=states,
                              origin_qualified=origin, common_measurement_qualified=common,
                              known_origin_violation=observed_violation,
                              known_common_violation=common_violation,
                              n_planned=len(seeds), n_numerically_unresolved=sum(not _fitted_measurement_trusted(r) for r in rows)))
    return dict(candidates=summaries, reach_endpoint=("measured_prefix_score" if prefix_grid is not None else "legacy_log_horizon"),
                measured_prefix_grid=prefix_grid,
                bootstrap=dict(unit="whole independent development seed, paired across chart",
                resamples=cfg["bootstrap_replicates"], seed=cfg["bootstrap_seed"],
                paired_indices_sha256=content_hash(indices), prediction_method="one shared whole planned seed drawn from each resampled bank, conditionally retained where that candidate origin is resolved",
                scope="pointwise conditional empirical bootstrap intervals on candidate-specific resolved planned origins; globally paired seed weights; not simultaneous bands, guaranteed predictive coverage, or unconditional performance over all initializations"))


def _summary_reach_interval(summary, requirement, field):
    prefix = summary.get("reach_prefix")
    if prefix is None:
        return summary["metrics"]["reach"][field]
    rows = _requested_prefix(prefix["scores"], requirement["minimum_horizon"])
    # A prefix is the minimum score over its measured lags. Any observed
    # upper bound below threshold excludes it, even when another lag is open.
    lower = [row[field][0] for row in rows]
    upper = [row[field][1] for row in rows]
    return [min(lower) if all(value is not None for value in lower) else None,
            min(value for value in upper if value is not None) if any(value is not None for value in upper) else None]


def _reach_target(summary, requirement):
    return .5 if summary.get("reach_prefix") is not None else math.log(requirement["minimum_horizon"])


def _summary_requirement(summary, requirement, relative_slack=0., origin_only=False):
    return _conjunction([summary["common_measurement_qualified" if origin_only else "admissible"],
                         _bound_gate(_summary_reach_interval(summary, requirement, "new_seed_prediction_interval"),
                                     _reach_target(summary, requirement)*(1+relative_slack)),
                         _bound_gate(summary["metrics"]["stability"]["new_seed_prediction_interval"], requirement["minimum_stability"]*(1+relative_slack))])


def _prediction_slack(summary, requirement):
    metrics = summary["metrics"]
    reach = _summary_reach_interval(summary, requirement, "new_seed_prediction_interval")[0]
    stability = metrics["stability"]["new_seed_prediction_interval"][0]
    return dict(reach=(reach/_reach_target(summary, requirement)-1) if reach is not None else None,
                stability=(stability/requirement["minimum_stability"]-1) if stability is not None else None,
                definition=("(fresh-seed lower prediction bound / threshold) - 1; reach is the minimum score over the requested measured prefix, threshold .5"
                            if summary.get("reach_prefix") is not None else
                            "(fresh-seed lower prediction bound / requirement) - 1; reach measured in log horizon"))


def _supported_reach(summary):
    """Certified measured prefix; its ties reflect grid resolution."""
    if summary.get("reach_prefix") is None:
        lower = summary["metrics"]["reach"]["new_seed_prediction_interval"][0]
        return lower if lower is not None else -math.inf
    result = 0.
    for point in summary["reach_prefix"]["scores"]:
        lower = point["new_seed_prediction_interval"][0]
        if lower is None or lower < .5:
            break
        result = point["tau"]
    return result


def _record_reach_bounds(record, requirement):
    if not _origin_measurement_resolved(record):
        return [None, None]
    rows = _prefix_rows(record)
    if rows is None:
        return horizon_log_bounds(record.get("horizon"))
    bounds = [row["simultaneous_interval"] for row in _requested_prefix(rows, requirement["minimum_horizon"])]
    return [min(bound[0] for bound in bounds), min(bound[1] for bound in bounds)]


def _paired_mean_summary(bounds, pairs, indices, cfg):
    """Pairwise-complete whole-seed inference, retaining the planned denominator."""
    resolved = np.asarray([all(_finite(v) for v in bound) for bound in bounds], bool)
    resolution = _resolution_summary([dict(seed=pair[0].get("seed")) for pair in pairs], resolved, cfg)
    result = _summary_bounds(bounds, indices, indices[:, 0], cfg["confidence"], resolved)
    result.update(resolution)
    result["interval_method"] = "paired planned-seed bootstrap; mean difference conditional on jointly resolved pairs; no independent resampling of controls"
    return result


def _paired_fiber_comparison(indexed, seeds, candidate_id, reference_id, requirement, cfg):
    """Candidate minus reference; equivalence and retention use paired intervals."""
    pairs = [(indexed.get((seed, candidate_id), dict(seed=seed)),
              indexed.get((seed, reference_id), dict(seed=seed))) for seed in seeds]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    indices = rng.integers(0, len(seeds), (cfg["bootstrap_replicates"], len(seeds)))
    beta, reach, stability = [], [], []
    for candidate, reference in pairs:
        valid = _origin_measurement_resolved(candidate) and _origin_measurement_resolved(reference)
        beta.append(_scalar_bounds(candidate["beta"]-reference["beta"] if valid else None))
        stability.append(_scalar_bounds(reference["information"]/candidate["information"]-1 if valid else None))
        left, right = _record_reach_bounds(candidate, requirement), _record_reach_bounds(reference, requirement)
        if valid and candidate_id == reference_id:
            reach.append([0., 0.])
        elif valid and candidate.get("reach_prefix") is not None and reference.get("reach_prefix") is not None:
            # Shared-stream pairing is preserved in the measured score difference.
            # Qualification still uses score uncertainty bounds; the paired bank
            # contrast uses per-network estimates, not independent CI endpoints.
            candidate_score = min(row["mean"] for row in _requested_prefix(_prefix_rows(candidate), requirement["minimum_horizon"]))
            reference_score = min(row["mean"] for row in _requested_prefix(_prefix_rows(reference), requirement["minimum_horizon"]))
            reach.append(_scalar_bounds(candidate_score-reference_score))
        else:
            reach.append([left[0]-right[1], left[1]-right[0]] if valid and all(_finite(x) for x in [*left, *right]) else [None, None])
    metrics = dict(beta_difference=_paired_mean_summary(beta, pairs, indices, cfg),
                   reach_difference=_paired_mean_summary(reach, pairs, indices, cfg),
                   stability_relative_difference=_paired_mean_summary(stability, pairs, indices, cfg))
    metrics["reach_difference"]["estimand"] = "mean paired difference of each network's minimum measured score over the requested prefix; whole-seed variability of the declared readout scores; legacy horizons retain interval arithmetic"
    beta_result = metrics["beta_difference"]
    metrics["beta_equivalent"] = (_bound_gate(beta_result["mean_confidence_interval"],
        -cfg["fiber_beta_equivalence_margin"], cfg["fiber_beta_equivalence_margin"])
        if beta_result["usable"] else None)
    for name, metric, minimum in (("reach_retained", "reach_difference", -cfg["fiber_reach_loss_margin"]),
                                 ("stability_retained", "stability_relative_difference", -cfg["fiber_stability_relative_loss_margin"])):
        metrics[name] = (_bound_gate(metrics[metric]["mean_confidence_interval"], minimum-1e-12)
                         if metrics[metric]["usable"] else None)
    # The response comparison uses the SAME paired resolved subset for both means.
    vectors = np.asarray([[[a.get("gain_kappa"), a.get("gain_eta")],
                           [b.get("gain_kappa"), b.get("gain_eta")]]
                          if _response_measurement_trusted(a) and _response_measurement_trusted(b)
                          else [[None, None], [None, None]] for a, b in pairs], float)
    resolved = np.isfinite(vectors).all(axis=(1, 2))
    gain = _resolution_summary([dict(seed=seed) for seed in seeds], resolved, cfg)
    gain.update(mean_difference=None, confidence_interval=[None, None], improvement=None,
        estimand="norm of candidate mean signed response minus norm of reference mean signed response on the same resolved planned pairs")
    if resolved.any():
        means = vectors[resolved].mean(axis=0)
        observed = float(np.linalg.norm(means[0])-np.linalg.norm(means[1]))
        mask = resolved[indices]
        counts = mask.sum(axis=1)
        boot = np.divide(np.where(mask[:, :, None, None], vectors[indices], 0.).sum(axis=1),
                         counts[:, None, None], out=np.zeros((len(indices), 2, 2)), where=counts[:, None, None] > 0)
        differences = np.linalg.norm(boot[:, 0], axis=1)-np.linalg.norm(boot[:, 1], axis=1)
        low, high = differences.copy(), differences.copy()
        low[counts == 0], high[counts == 0] = -np.inf, np.inf
        tail = (1-cfg["confidence"])/2
        interval = [_quantile(low, tail), _quantile(high, 1-tail, True)]
        gain.update(mean_difference=observed, confidence_interval=interval,
                    improvement=_bound_gate(interval, 0., strict_minimum=True) if gain["usable"] else None)
    metrics.update(candidate_id=candidate_id, reference_candidate_id=reference_id, gain_difference=gain)
    return metrics


def _intervals_overlap(a, b):
    return bool(max(a[0], b[0]) <= min(a[1], b[1])) if all(_finite(v) for v in [*a, *b]) else None


def _freeze_fiber(anchor, eligible_ids, by_id, indexed, seeds, requirement, cfg):
    comparisons, members = [], [anchor]
    for key in sorted(set(eligible_ids)-{anchor}):
        row = _paired_fiber_comparison(indexed, seeds, key, anchor, requirement, cfg)
        row["prediction_intervals_overlap"] = dict(
            reach=_intervals_overlap(_summary_reach_interval(by_id[key], requirement, "new_seed_prediction_interval"),
                                     _summary_reach_interval(by_id[anchor], requirement, "new_seed_prediction_interval")),
            stability=_intervals_overlap(by_id[key]["metrics"]["stability"]["new_seed_prediction_interval"],
                                         by_id[anchor]["metrics"]["stability"]["new_seed_prediction_interval"]))
        row["eligible"] = _conjunction([row["beta_equivalent"], row["reach_retained"], row["stability_retained"],
                                        *row["prediction_intervals_overlap"].values()])
        comparisons.append(row)
        if row["eligible"] is True:
            members.append(key)
    gain_lower = lambda key: by_id[key]["gain"]["mean_vector_norm_confidence_interval"][0]
    selected = min(members, key=lambda key: (-gain_lower(key), key))
    alternatives = sorted(set(members)-{selected})
    # Freeze the largest available gain contrast; do not choose a comparator on validation.
    comparator = min(alternatives, key=lambda key: (gain_lower(key), key)) if alternatives else None
    return dict(anchor_candidate_id=anchor, member_candidate_ids=sorted(members),
        selected_candidate_id=selected, comparator_candidate_id=comparator, informative=bool(alternatives),
        comparisons=comparisons,
        tolerances=dict(beta_equivalence=cfg["fiber_beta_equivalence_margin"],
                        maximum_mean_reach_loss=cfg["fiber_reach_loss_margin"],
                        maximum_mean_relative_stability_loss=cfg["fiber_stability_relative_loss_margin"]),
        selection_rule="maximize bank mean-response norm confidence lower bound within the qualified approximate fiber; tie candidate ID",
        comparison_rule="selected realization versus remaining fiber member with smallest development gain lower bound; tie candidate ID",
        scope="paired beta equivalence, overlapping fresh-seed reach/stability prediction intervals, bounded paired objective degradation, and unchanged original requirement qualification; interval overlap alone is not equivalence")


def _objective_interior(summary, summaries):
    """Interior in the measured compromise, independent of Cartesian chart edges."""
    qualified = [row for row in summaries if row["admissible"] is True]
    stability = summary["metrics"]["stability"]["new_seed_prediction_interval"][0]
    reach = _supported_reach(summary)
    # A trade-off point has a stability-better and a reach-better measured alternative.
    return any(row["metrics"]["stability"]["new_seed_prediction_interval"][0] > stability for row in qualified) and any(
        _supported_reach(row) > reach for row in qualified)


def _first_stage_navigation(selections, by_id):
    """Require requirement-dependent front choices before fiber realization."""
    positive = [row for row in selections if row["predicted_feasible"]]
    anchor_ids = sorted({row["anchor_candidate_id"] for row in positive})
    realized_ids = sorted({row["selected_candidate_id"] for row in positive})
    if len(anchor_ids) < 2:
        raise ValueError("navigation requires at least two distinct first-stage anchors; different fiber realizations of one anchor do not establish front navigation")
    points = []
    for key in anchor_ids:
        summary = by_id[key]
        points.append(dict(candidate_id=key,
            requirement_ids=[row["requirement_id"] for row in positive if row["anchor_candidate_id"] == key],
            supported_reach=_supported_reach(summary),
            stability_prediction_lower_bound=summary["metrics"]["stability"]["new_seed_prediction_interval"][0],
            beta_mean_interval=summary["metrics"]["beta"]["mean_interval"],
            beta_prediction_interval=summary["metrics"]["beta"]["new_seed_prediction_interval"]))
    coordinates = {(row["supported_reach"], row["stability_prediction_lower_bound"]) for row in points}
    if len(coordinates) < 2:
        raise ValueError("navigation requires at least two distinct measured first-stage objective points; different anchor IDs with identical objective coordinates are insufficient")
    contrasts = []
    for index, left in enumerate(points):
        for right in points[index+1:]:
            contrasts.append(dict(candidate_id=right["candidate_id"], reference_candidate_id=left["candidate_id"],
                supported_reach_difference=right["supported_reach"]-left["supported_reach"],
                stability_prediction_lower_bound_difference=right["stability_prediction_lower_bound"]-left["stability_prediction_lower_bound"],
                beta_mean_difference_interval=[right["beta_mean_interval"][0]-left["beta_mean_interval"][1],
                                               right["beta_mean_interval"][1]-left["beta_mean_interval"][0]]))
    return dict(anchor_candidate_ids=anchor_ids, distinct_anchor_count=len(anchor_ids),
        distinct_measured_objective_count=len(coordinates), anchors=points, anchor_coordinate_differences=contrasts,
        final_realization_candidate_ids=realized_ids, distinct_final_realization_count=len(realized_ids),
        scope="design check on first-stage anchors: at least two IDs and two measured objective-coordinate pairs; coordinate differences are descriptive frozen estimates, not confidence bounds or evidence of statistically resolved separation; fiber realization count is reported separately")


def _validate_requirements(requirements):
    if (len(requirements) != 4 or {r.get("kind") for r in requirements} != set(REQUIREMENT_KINDS)
            or len({r.get("id") for r in requirements}) != 4
            or any(not isinstance(r.get("id"), str) or not r["id"] for r in requirements)):
        raise ValueError("require exactly one explicit requirement of each registered kind with unique IDs")
    for req in requirements:
        if (not _finite(req.get("minimum_horizon")) or req["minimum_horizon"] <= 1
                or not _finite(req.get("minimum_stability")) or req["minimum_stability"] <= 0):
            raise ValueError("requirements need a horizon >1 and positive stability")


def _negative_chart_rows(indexed, candidates, seeds, requirement, qualified_ids, cfg):
    """Expose all coordinates, including witnesses at development-unqualified points."""
    rows = []
    qualified = set(qualified_ids)
    for candidate in candidates:
        key = candidate["candidate_id"]
        for seed in seeds:
            row = indexed.get((seed, key), {})
            info = _fitted_value(row, "information")
            rows.append(dict(candidate_id=key, seed=seed, development_qualified=key in qualified,
                             origin_measurement_resolved=_origin_measurement_resolved(row),
                             horizon=deepcopy(row.get("horizon")),
                             reach_prefix=deepcopy(row.get("reach_prefix")),
                             log_horizon_interval=horizon_log_bounds(row.get("horizon")),
                             stability=1/info if _finite(info) and info > 0 else None,
                             beta=_fitted_value(row, "beta"), task_score=row.get("task_score"),
                             origin_task_score=row.get("origin_task_score"),
                             stationary=_truth(row.get("stationary")), support_valid=_truth(row.get("support_valid")),
                             common_conditions=_common_admissibility(row, cfg),
                             beta_upper_margin=_band_constraints(row, cfg),
                             reach_stability_attained=_reach_stability_outcome(row, requirement),
                             common_requirement_attained=requirement_outcome(row, requirement, cfg, include_band=False)))
    return rows


def review_missingness(records, candidates, requirements, selections, development_seeds,
                       cfg, power_review):
    """Prospective unknown budget, using paired endpoint labels at frozen choices.

    Empirical failure rates are diagnostics, not estimates of zero future risk.
    Explicit review assumptions set the prospective unknown allowances and the
    success probabilities among resolved seeds. Power uses their net product.
    """
    expected_keys = {"positive_resolved_accuracy", "negative_resolved_accuracy",
                     "positive_unknown_fraction", "negative_unknown_fraction", "unknown_budget_reviewed"}
    if not isinstance(power_review, dict) or set(power_review)-expected_keys:
        raise ValueError("explicit power_review with resolved accuracies and unknown allowances is required")
    for name in ("positive", "negative"):
        accuracy, unknown = power_review.get(f"{name}_resolved_accuracy"), power_review.get(f"{name}_unknown_fraction")
        if not _finite(accuracy) or not 0 < accuracy <= 1 or not _finite(unknown) or not 0 <= unknown < 1:
            raise ValueError("power_review needs explicit resolved accuracies in (0,1] and unknown fractions in [0,1)")
    if not isinstance(power_review.get("unknown_budget_reviewed", False), bool):
        raise ValueError("power_review unknown_budget_reviewed must be Boolean")
    seeds, n = list(development_seeds), cfg["validation_seed_count"]
    indexed = _records_by_key(records, candidates, seeds, complete=True)
    reqs = {r["id"]: r for r in requirements}
    positive = [s for s in selections if s["predicted_feasible"]]
    negative = next(s for s in selections if not s["predicted_feasible"])
    control_ids = sorted({s["selected_candidate_id"] for s in positive})
    per_control = []
    for key in control_ids:
        selected_queries = [s["requirement_id"] for s in positive if s["selected_candidate_id"] == key]
        origin_unknown = [not _origin_measurement_resolved(indexed[(seed, key)]) for seed in seeds]
        query_unknown = [any(requirement_outcome(indexed[(seed, key)], reqs[query], cfg) is None
                             for query in selected_queries) for seed in seeds]
        per_control.append(dict(candidate_id=key, requirement_ids=selected_queries, n_planned=len(seeds),
                                origin_unresolved=sum(origin_unknown), origin_unresolved_fraction=sum(origin_unknown)/len(seeds),
                                origin_unresolved_fraction_interval=probability_interval(sum(origin_unknown), 0, len(seeds), cfg["confidence"]),
                                endpoint_unresolved=sum(query_unknown), endpoint_unresolved_fraction=sum(query_unknown)/len(seeds),
                                endpoint_unresolved_fraction_interval=probability_interval(sum(query_unknown), 0, len(seeds), cfg["confidence"]),
                                endpoint_unresolved_seed_ids=[seed for seed, missing in zip(seeds, query_unknown) if missing]))
    positive_labels = [_conjunction(requirement_outcome(indexed[(seed, s["selected_candidate_id"])], reqs[s["requirement_id"]], cfg)
                                    for s in positive) for seed in seeds]
    negative_attainment = [requirement_outcome(indexed[(seed, negative["negative_candidate_id"])], reqs[negative["requirement_id"]], cfg, include_band=False)
                          for seed in seeds]
    negative_labels = [None if label is None else not label for label in negative_attainment]
    union = min(1., sum(r["endpoint_unresolved_fraction"] for r in per_control))
    classes = {}
    for name, labels, conservative in (("positive", positive_labels, union),
                                      ("negative", negative_labels, sum(v is None for v in negative_labels)/len(seeds))):
        unknown = sum(v is None for v in labels)
        allowance = power_review[f"{name}_unknown_fraction"]
        if allowance+1e-12 < conservative:
            raise ValueError(f"{name} unknown allowance {allowance:g} is below the conservative empirical rate {conservative:g}")
        resolved_accuracy = power_review[f"{name}_resolved_accuracy"]
        net = (1-allowance)*resolved_accuracy
        if net <= cfg[f"{name}_accuracy_threshold"]:
            raise ValueError(f"{name} net planning accuracy after unknowns must exceed its null benchmark")
        labels_resolved = [label for label in labels if label is not None]
        classes[name] = dict(n_development_planned=len(seeds), observed_unknown=unknown,
            paired_observed_unknown_fraction=unknown/len(seeds),
            paired_unknown_fraction_interval=probability_interval(unknown, 0, len(seeds), cfg["confidence"]),
            unknown_seed_ids=[seed for seed, label in zip(seeds, labels) if label is None],
            observed_successes=sum(v is True for v in labels), observed_failures=sum(v is False for v in labels),
            observed_accuracy_among_resolved=sum(v is True for v in labels_resolved)/len(labels_resolved) if labels_resolved else None,
            conservative_empirical_unknown_fraction=conservative,
            expected_unknowns_from_empirical_rate=n*conservative,
            reviewed_unknown_fraction=allowance, expected_unknowns_under_review=n*allowance,
            reviewed_accuracy_among_resolved=resolved_accuracy, net_planning_accuracy=net,
            conditional_accuracy_needed_for_reference_net_accuracy=cfg[f"planning_{name}_accuracy"]/(1-allowance),
            reference_net_accuracy=cfg[f"planning_{name}_accuracy"])
    exceeds = any(r["expected_unknowns_under_review"] > 2 for r in classes.values())
    if exceeds and power_review.get("unknown_budget_reviewed") is not True:
        raise ValueError("more than two expected unknowns per class requires explicit power_review.unknown_budget_reviewed and a prospective sample-size review")
    power_cfg = {**cfg, "planning_positive_accuracy": classes["positive"]["net_planning_accuracy"],
                 "planning_negative_accuracy": classes["negative"]["net_planning_accuracy"]}
    power = power_qualification(power_cfg)
    if not power["conditionally_qualified"]:
        raise ValueError("net prospective class accuracies after unknowns do not meet the joint-power requirement; revise the planned validation size before freeze")
    power["reviewed_with_development"] = True
    power["accuracy_definition"] = "(1 - reviewed unknown fraction) * reviewed class accuracy among resolved seeds; unknowns counted adversely"
    return dict(positive_controls=per_control, classes=classes, power_qualification=power,
                positive_conservative_union_unknown_fraction=union,
                positive_independence_scenario_unknown_fraction=1-math.prod(1-r["endpoint_unresolved_fraction"] for r in per_control),
                independence_scenario_scope="illustrative only; unique controls, never an assumed independence model for the primary test",
                expected_unknown_review_threshold=2, expected_unknown_threshold_exceeded=exceeds,
                explicit_unknown_budget_review=power_review.get("unknown_budget_reviewed", False),
                unique_positive_control_count=len(control_ids), validation_seed_count=n,
                scope="paired development endpoint labels, with known violations resolving failure; empirical union bound deduplicates selected controls; allowances and resolved accuracies are explicit prospective assumptions, not fitted guarantees; a zero observed rate does not imply no future missingness; small development banks leave broad uncertainty; increasing n improves power but does not lower the unknown fraction or expected count")


def freeze_navigation(records, candidates, requirements, development_seeds, validation_seeds,
                      cfg=None, *, reviewed=False, lyapunov_review=None, power_review=None,
                      negative_records=None, fiber_secondary=None):
    """Freeze only a complete, qualified and explicitly reviewed development bank.

    Requirements are supplied by the review, never fabricated to make validation
    succeed. All origins are measured on the complete chart; response branches
    use the frozen subset. Power is conditional on declared class accuracies,
    not established by the development bank.
    """
    if reviewed is not True:
        raise ValueError("explicit development review and numerical requirements required before freeze")
    cfg = navigation_config(**(cfg or {}))
    records, candidates, requirements = list(records), list(candidates), list(requirements)
    dev, val = list(development_seeds), list(validation_seeds)
    if (len(val) != cfg["validation_seed_count"] or len(set(val)) != len(val)
            or set(dev) & set(val) or any(not isinstance(s, (int, np.integer)) or s < 0 for s in [*dev, *val])):
        raise ValueError("need the configured number of unique validation seeds, at least 24, disjoint from development")
    _validate_requirements(requirements)
    if fiber_secondary is not None and (not isinstance(fiber_secondary, dict)
            or set(fiber_secondary) != {"id", "reviewed"}
            or fiber_secondary.get("id") != FIBER_CATEGORICAL_CONTRACT
            or fiber_secondary.get("reviewed") is not True):
        raise ValueError("categorical fiber secondary requires its explicit named reviewed declaration")
    development = summarize_development(records, candidates, dev, cfg)
    by_id = {row["candidate_id"]: row for row in development["candidates"]}
    chart = {row["candidate_id"]: row for row in candidates}
    indexed = _records_by_key(records, candidates, dev, complete=True)
    negative_indexed, negative_by_id = indexed, by_id
    if negative_records is not None:
        negative_records = list(negative_records)
        negative_indexed = _records_by_key(negative_records, candidates, dev, complete=True)
        # The optional precision endpoint cannot alter training, stability,
        # response, qualification evidence or the positive selection map.
        reach_fields = {"horizon", "reach_precision", "reach_prefix", "requested_prefix_attainment",
            "kernel_measurement_status", "kernel_numerical_resolved", "kernel_numerical_failure",
            "kernel_fit_replicates", "kernel_train_samples_per_fit", "kernel_fitting_blocks",
            "kernel_samples_per_block", "reach_endpoint_contract", "negative_reach_provenance"}
        for key, row in indexed.items():
            if {k: v for k, v in row.items() if k not in reach_fields} != {
                    k: v for k, v in negative_indexed[key].items() if k not in reach_fields}:
                raise ValueError("negative precision overlay may change reach fields only")
        negative_development = summarize_development(negative_records, candidates, dev, cfg)
        negative_by_id = {row["candidate_id"]: row for row in negative_development["candidates"]}
    selections = []
    for req in requirements:
        is_negative = req["kind"] == "infeasible"
        request_by_id = negative_by_id if is_negative else by_id
        states = {key: _summary_requirement(summary, req,
                  relative_slack=0. if is_negative else cfg["prediction_relative_slack"],
                  origin_only=is_negative) for key, summary in request_by_id.items()}
        if is_negative:
            states = {key: state if request_by_id[key]["common_measurement_qualified"] is True else None
                      for key, state in states.items()}
        feasible = sorted(key for key, state in states.items() if state is True)
        if req["kind"] == "infeasible":
            eligible = [key for key, summary in request_by_id.items() if summary["common_measurement_qualified"] is True]
            if not eligible:
                raise ValueError("negative query requires a common-measurement-qualified nearest candidate")
            if not all(states[key] is False for key in eligible):
                raise ValueError("infeasible requirement needs a known exclusion for every qualified chart candidate")
            def shortfall(key):
                metrics = request_by_id[key]["metrics"]
                reach = _summary_reach_interval(request_by_id[key], req, "mean_interval")[0]
                stability = metrics["stability"]["mean_interval"][0]
                if reach is None or stability is None:
                    return math.inf
                return max(0., 1-reach/_reach_target(request_by_id[key], req))**2+max(0., 1-stability/req["minimum_stability"])**2
            nearest = min(eligible, key=lambda key: (shortfall(key), key))
            if not math.isfinite(shortfall(nearest)):
                raise ValueError("negative nearest-candidate coordinates are unresolved")
            selections.append(dict(requirement_id=req["id"], selected_candidate_id=None,
                                   negative_candidate_id=nearest, negative_selection_cost=shortfall(nearest),
                                   predicted_feasible=False, candidate_predictions=states,
                                   qualified_candidate_ids=sorted(eligible),
                                   unqualified_candidate_ids=sorted(set(by_id)-set(eligible)),
                                   negative_selection_rule=("minimum squared relative shortfall in development mean lower prefix score bound versus .5 and inverse information among common-qualified candidates; tie candidate ID"
                                       if development["reach_endpoint"] == "measured_prefix_score" else
                                       "minimum squared relative shortfall in development mean log horizon and inverse information among common-qualified candidates; tie candidate ID"),
                                   negative_scope="infeasible on the qualified chart under common measurement and task conditions; primary test is nonattainment at the frozen nearest candidate; unqualified chart points remain unresolved and are reported descriptively"))
            continue
        if len(feasible) < 2:
            raise ValueError(f"{req['id']}: need at least two qualified admissible candidates")
        fully_resolved = [key for key in feasible if by_id[key]["fully_resolved_bank"]]
        # Resolution is an explicit feasible-set restriction before epsilon optimization.
        eligible = fully_resolved or feasible
        stability = lambda key: by_id[key]["metrics"]["stability"]["new_seed_prediction_interval"][0]
        anchor = min(eligible, key=lambda key: (-stability(key), -_supported_reach(by_id[key]), key))
        reach_first = min(eligible, key=lambda key: (-_supported_reach(by_id[key]), -stability(key), key))
        if req["kind"] == "interior" and not _objective_interior(by_id[anchor], by_id.values()):
            raise ValueError("interior requirement must select a measured trade-off point with both a stability-better and a reach-better qualified alternative; physical chart boundary is allowed")
        fiber = _freeze_fiber(anchor, eligible, by_id, indexed, dev, req, cfg)
        selected = fiber["selected_candidate_id"]
        slack = _prediction_slack(by_id[selected], req)
        if (req["kind"] == "near_envelope"
                and min(slack["reach"], slack["stability"]) > cfg["near_envelope_max_relative_slack"]):
            raise ValueError("near-envelope query must approach a fresh-seed lower prediction bound within the frozen margin")
        selections.append(dict(requirement_id=req["id"], selected_candidate_id=selected,
                               predicted_feasible=True, candidate_predictions=states,
                               qualified_candidate_ids=feasible, selection_candidate_ids=eligible,
                               anchor_candidate_id=anchor, reach_first_candidate_id=reach_first,
                               anchor_stability_prediction_lower_bound=stability(anchor), fiber=fiber,
                               selection_domain=("fully_resolved_qualified_banks" if fully_resolved else "usable_qualified_banks_at_least_90_percent"),
                               physical_chart_interior=bool(chart[selected].get("interior", False)),
                               objective_interior=_objective_interior(by_id[anchor], by_id.values()),
                               fully_resolved_candidate_ids=fully_resolved,
                               selected_bank_fully_resolved=by_id[selected]["fully_resolved_bank"],
                               minimum_required_relative_slack=cfg["prediction_relative_slack"],
                               selected_prediction_relative_slack=slack,
                               candidate_prediction_relative_slack={key: _prediction_slack(by_id[key], req) for key in feasible}))
    first_stage_navigation = _first_stage_navigation(selections, by_id)
    informative = sum(selection.get("fiber", {}).get("informative", False) for selection in selections)
    if informative < cfg["minimum_informative_fibers"]:
        raise ValueError("two-stage navigation requires the declared number of informative approximate fibers; revise requirements or prospectively limit the claim before validation")
    missingness = review_missingness(records, candidates, requirements, selections, dev, cfg, power_review)
    power = missingness["power_qualification"]
    frozen = dict(contract=CONTRACT, reviewed=True, config=cfg, candidates=deepcopy(candidates),
                  scientific_interpretation="offline_joint_review",
                  interpretation_scope="registered statistical endpoints and diagnostics require joint scientific review; no automatic paper-level success or universal-superiority claim",
                  requirements=deepcopy(requirements), selections=selections, development=development,
                  first_stage_navigation=first_stage_navigation,
                  development_seeds=dev, validation_seeds=val,
                  seed_manifest_sha256=content_hash(dict(development=dev, validation=val)),
                  development_records_sha256=content_hash(sorted(records, key=lambda r: (r["seed"], r["candidate_id"]))),
                  config_sha256=content_hash(cfg), selection_rule=
                      "restrict to fully resolved qualified banks when available; maximize fresh-seed stability prediction lower bound subject to requested measured-prefix reach and stability lower bounds plus declared slack; ties by supported reach then candidate ID; then maximize gain lower bound on the qualified approximate fiber",
                  secondary_selection_rule="reach-first epsilon rule on the same explicit feasible subset: longest supported measured prefix, ties by stability prediction lower bound then candidate ID",
                  fiber_protocol=dict(informative_requirement_count=informative,
                      minimum_informative_fibers=cfg["minimum_informative_fibers"],
                      two_stage_claim_qualified=bool(informative >= max(1, cfg["minimum_informative_fibers"])),
                      scope="an informative fiber has at least two qualified realizations; a one-member fiber does not test the second stage; physical grid boundary does not exclude a front-interior realization"),
                  reach_endpoint=development["reach_endpoint"],
                  reach_margin_definition=("relative to score threshold .5, not horizon: 2% requires every prefix fresh-seed lower bound >=.51; near-envelope reach slack is minimum prefix lower bound/.5 - 1"
                      if development["reach_endpoint"] == "measured_prefix_score" else "relative margin in log horizon"),
                  coordinate_definition="unit-scaled log(kappa_act/kappa_ref), log(eta_G/eta_ref); finite-time norm of two directional responses",
                  gain_interval_method="whole-seed bootstrap confidence ball for signed mean response vector; project by max(0, norm(mean)-radius), norm(mean)+radius; approximate pointwise confidence, not percentile bootstrap of positive norms",
                  primary_test="one intersection-union test; maximum of two one-sided exact binomial p-values, all planned seeds, unresolved adverse",
                  primary_benchmark="fixed majority (.5) accuracy benchmark set before development; not a calibrated classifier chance rate or high-reliability guarantee",
                  power_qualification=power, power_review=deepcopy(power_review), missingness_review=missingness,
                  prediction_scope="empirical prediction on this finite physical chart and declared task/probe budget; no full-Fisher, universal-reach or failure-free-training claim")
    informative_selections = [row for row in selections if row.get("fiber", {}).get("informative")]
    req_kinds = {req["id"]: req["kind"] for req in requirements}
    chosen_secondary = min(informative_selections, key=lambda row: (req_kinds[row["requirement_id"]] != "interior", row["requirement_id"])) if informative_selections else None
    frozen["fiber_protocol"]["prespecified_secondary_requirement_id"] = chosen_secondary["requirement_id"] if chosen_secondary else None
    frozen["fiber_protocol"]["secondary_rule"] = "one frozen paired contrast: informative interior query first, otherwise requirement ID; other fiber contrasts are descriptive"
    if fiber_secondary is not None:
        if development["reach_endpoint"] != "measured_prefix_score":
            raise ValueError("categorical fiber secondary requires measured-prefix reach")
        frozen["fiber_protocol"]["categorical_secondary"] = dict(
            reviewed_request=deepcopy(fiber_secondary),
            requirement_id=frozen["fiber_protocol"]["prespecified_secondary_requirement_id"],
            attainment="both frozen realizations attain every measured lag through the same requested prefix; all planned paired seeds retained",
            paired_criteria="unchanged beta equivalence, stability retention and response improvement; preservation against the stage-one anchor reported separately",
            inference="paired attainment counts and probability interval; no new binomial gate or automatic categorical success claim",
            continuous_secondary_unchanged=True)
    frozen["development_prediction_coverage"] = development_prediction_coverage(records, candidates, dev, cfg, requirements)
    frozen["lyapunov_review"] = deepcopy(lyapunov_review)
    negative_selection = next(s for s in selections if not s["predicted_feasible"])
    negative_requirement = next(r for r in requirements if r["kind"] == "infeasible")
    frozen["development_negative_chart"] = dict(
        rows=_negative_chart_rows(negative_indexed, candidates, dev,
                                  negative_requirement, negative_selection["qualified_candidate_ids"], cfg),
        scope="every planned development seed and chart point, including raw reach/stability witnesses at unqualified points; qualification failure is not demonstrated infeasibility")
    if negative_records is not None:
        frozen["negative_development_records_sha256"] = content_hash(sorted(negative_records, key=lambda r: (r["seed"], r["candidate_id"])))
        frozen["negative_development_endpoint_scope"] = "development exclusion and nearest-candidate selection only; positive map, prediction coverage, power review and validation retain the original instrument"
    frozen["comparators"] = freeze_comparators(development, candidates, records, dev, cfg, lyapunov_review)
    frozen["validation_response_candidate_ids"] = validation_response_candidates(frozen)
    frozen["validation_response_scope"] = "union of positive selections, epsilon anchors, reach-first alternatives, all frozen fiber members, development-admissible candidates and frozen comparators; all other chart points receive origin measurements only"
    frozen["freeze_sha256"] = content_hash(frozen)
    return frozen


def validation_response_candidates(frozen):
    """Deterministic prospective response subset, never chosen on validation."""
    ids = {r["candidate_id"] for r in frozen["development"]["candidates"] if r["admissible"] is True}
    ids.update(s["selected_candidate_id"] for s in frozen["selections"] if s["predicted_feasible"])
    for selection in frozen["selections"]:
        if selection["predicted_feasible"]:
            ids.update(selection.get("fiber", {}).get("member_candidate_ids", []))
            ids.update(key for key in (selection.get("anchor_candidate_id"), selection.get("reach_first_candidate_id")) if key is not None)
    ids.update(c["selected_candidate_id"] for c in frozen["comparators"].values()
               if c["selected_candidate_id"] is not None)
    return sorted(ids)


def validate_freeze(frozen, records=None, *, negative_records=None):
    """Hash validation plus optional deterministic replay against development records."""
    if frozen.get("contract") != CONTRACT or frozen.get("reviewed") is not True:
        raise ValueError("unrecognized or unreviewed navigation freeze")
    body = {k: v for k, v in frozen.items() if k != "freeze_sha256"}
    if frozen.get("freeze_sha256") != content_hash(body):
        raise ValueError("navigation freeze hash mismatch")
    if frozen.get("config_sha256") != content_hash(frozen["config"]):
        raise ValueError("navigation configuration hash mismatch")
    navigation_config(**frozen["config"])
    if frozen.get("validation_response_candidate_ids") != validation_response_candidates(frozen):
        raise ValueError("navigation validation response subset mismatch")
    if records is not None:
        if frozen.get("negative_development_records_sha256") and negative_records is None:
            raise ValueError("freeze replay requires its declared negative precision records")
        replay = freeze_navigation(records, frozen["candidates"], frozen["requirements"],
                                   frozen["development_seeds"], frozen["validation_seeds"],
                                   frozen["config"], reviewed=True, lyapunov_review=frozen.get("lyapunov_review"),
                                   power_review=frozen.get("power_review"), negative_records=negative_records,
                                   fiber_secondary=frozen.get("fiber_protocol", {}).get("categorical_secondary", {}).get("reviewed_request"))
        if replay["freeze_sha256"] != frozen["freeze_sha256"]:
            raise ValueError("navigation freeze does not replay against development archive")
    return True


def _crossing(betas, exponents, orientation):
    """One measured sign crossing on an explicitly ordered, monotone-beta route."""
    if len(betas) < 2 or not np.isfinite([*betas, *exponents]).all():
        return None
    steps = np.diff(betas)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        return None
    events = []
    for i, (left, right) in enumerate(zip(exponents, exponents[1:])):
        if left*right > 0 or left == right:
            continue
        slope = (right-left)/(betas[i+1]-betas[i])
        if slope*orientation <= 0:
            return None
        beta = betas[i]-left*(betas[i+1]-betas[i])/(right-left)
        if not any(abs(beta-event["beta"]) < 1e-12 for event in events):
            events.append(dict(beta=float(beta), bracket_indices=[i, i+1], slope=float(slope)))
    return events[0] if len(events) == 1 else None


def freeze_comparators(development, candidates, records, development_seeds, cfg=None, lyapunov_review=None,
                       *, nominate_lyapunov=True):
    """Secondary selectors use development only; none enters the primary test.

    Fisher means the scalar fitted tail-curvature rule. A Lyapunov comparator
    requires a measured, resolved crossing on an explicitly reviewed physical
    route; the two-dimensional chart is never silently sorted into a trajectory.
    """
    cfg = navigation_config(**(cfg or {}))
    eligible = [r for r in development["candidates"] if r["common_measurement_qualified"] is True]
    fisher = dict(status="unresolved", selected_candidate_id=None,
                  rule="maximum development mean fitted scalar information among common measurement/task-qualified candidates; tie candidate ID",
                  scope="scalar fitted tail curvature; not full control-space Fisher information")
    if eligible:
        selected = min(eligible, key=lambda r: (-r["metrics"]["information"]["mean_interval"][0], r["candidate_id"]))
        fisher.update(status="selected", selected_candidate_id=selected["candidate_id"])
    lyap = dict(status="unreviewed_route", selected_candidate_id=None,
                scope="secondary descriptive crossing; conditional on reviewed route, convergence, and finite chart; not a primary-test gate")
    reach = dict(status="measured_prefix_unavailable", selected_candidate_id=None,
        rule="largest contiguous measured prefix whose development fresh-seed lower score bounds reach .5 among common measurement/task-qualified candidates; ties by candidate ID",
        scope="reach-only selection on the measured grid; no interpolation, unmeasured-horizon extrapolation, stability tie-break or steerability tie-break")
    prefix_eligible = [row for row in eligible if row.get("reach_prefix") is not None]
    if prefix_eligible:
        measured = []
        for row in prefix_eligible:
            attained = []
            for point in row["reach_prefix"]["scores"]:
                lower = point["new_seed_prediction_interval"][0]
                if lower is None or lower < .5:
                    break
                attained.append(point["tau"])
            measured.append(dict(candidate_id=row["candidate_id"], attained_prefix=attained[-1] if attained else None))
        selected = min(measured, key=lambda row: (-(row["attained_prefix"] or 0.), row["candidate_id"]))
        reach.update(status="selected" if selected["attained_prefix"] is not None else "no_prefix_attained",
                     selected_candidate_id=selected["candidate_id"] if selected["attained_prefix"] is not None else None,
                     attained_prefix=selected["attained_prefix"], candidate_prefixes=measured)
    result = dict(fisher=fisher, reach=reach, lyapunov=lyap)
    if lyapunov_review is None:
        return result
    route = lyapunov_review.get("candidate_ids", [])
    orientation = lyapunov_review.get("orientation")
    margin = lyapunov_review.get("beta_equivalence_margin")
    ids = {c["candidate_id"] for c in candidates}
    if (len(route) < 2 or len(route) != len(set(route)) or not set(route) <= ids
            or orientation not in (-1, 1) or not _finite(margin) or margin <= 0):
        raise ValueError("Lyapunov review needs a unique physical route, orientation +/-1, and positive beta equivalence margin")
    lyap.update(orientation=orientation, beta_equivalence_margin=float(margin), route_candidate_ids=list(route))
    indexed = _records_by_key(records, candidates, list(development_seeds), complete=True)
    route_rows = [[indexed[(seed, key)] for key in route] for seed in development_seeds]
    lyap.update(planned_route_measurements=len(route)*len(development_seeds),
                resolved_route_measurements=sum(r.get("lyapunov_converged") is True
                    and _finite(r.get("lyapunov_exponent")) and _finite(_fitted_value(r, "beta"))
                    for rows in route_rows for r in rows))
    if any(r.get("lyapunov_converged") is not True or not _finite(r.get("lyapunov_exponent")) or not _finite(_fitted_value(r, "beta"))
           for rows in route_rows for r in rows):
        lyap["status"] = "crossing_measurements_unresolved"
        return result
    betas = np.asarray([[r["beta"] for r in rows] for rows in route_rows], float)
    exponents = np.asarray([[r["lyapunov_exponent"] for r in rows] for rows in route_rows], float)
    observed = _crossing(betas.mean(axis=0), exponents.mean(axis=0), orientation)
    if observed is None:
        lyap["status"] = "no_unique_oriented_crossing_in_chart"
        return result
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    indices = rng.integers(0, len(development_seeds), (cfg["bootstrap_replicates"], len(development_seeds)))
    boot = [_crossing(betas[index].mean(axis=0), exponents[index].mean(axis=0), orientation) for index in indices]
    resolved = [row["beta"] for row in boot if row is not None]
    tail = (1-cfg["confidence"])/2
    interval = ([_quantile(resolved, tail), _quantile(resolved, 1-tail, True)] if resolved else [None, None])
    lyap.update(crossing_beta=observed["beta"], crossing_beta_interval=interval,
                bootstrap_resolved=len(resolved), bootstrap_planned=len(indices),
                interval_scope="whole-seed paired bootstrap on the reviewed route; conditional on a resolved crossing if any bootstrap crossings are missing",
                bracket_candidate_ids=[route[i] for i in observed["bracket_indices"]])
    if len(resolved) != len(indices):
        lyap["status"] = "crossing_interval_unresolved"
        return result
    lyap.update(status="crossing_resolved", interval_inside_beta_one_margin=bool(1-margin <= interval[0] and interval[1] <= 1+margin))
    common_ids = {r["candidate_id"] for r in eligible}
    bracket = [i for i in observed["bracket_indices"] if route[i] in common_ids]
    if bracket and nominate_lyapunov:
        index = min(bracket, key=lambda i: (abs(exponents.mean(axis=0)[i]), route[i]))
        lyap.update(selected_candidate_id=route[index],
                    selection_rule="common-qualified measured bracket endpoint with smallest absolute development mean Lyapunov exponent; tie candidate ID")
    return result


def exact_binomial_greater(successes, planned, null_probability):
    if not 0 <= successes <= planned or planned < 1 or not 0 < null_probability < 1:
        raise ValueError("invalid binomial inputs")
    return min(1., sum(math.comb(planned, k)*null_probability**k*(1-null_probability)**(planned-k)
                       for k in range(successes, planned+1)))


def prospective_power(planned=24, null_accuracy=.5, alpha=.05,
                      true_accuracies=(.8, .9, .95)):
    """Exact planning power; no assumed independence between the two classes."""
    if int(planned) != planned or planned < 24 or not 0 < alpha < 1:
        raise ValueError("this protocol requires at least 24 planned validation seeds")
    planned = int(planned)
    critical = next((k for k in range(planned+1)
                     if exact_binomial_greater(k, planned, null_accuracy) <= alpha), None)
    if any(not _finite(p) or not 0 < p <= 1 for p in true_accuracies):
        raise ValueError("invalid prospective accuracy")
    powers = {str(p): (1. if p == 1 else exact_binomial_greater(critical, planned, p)) if critical is not None else 0.
              for p in true_accuracies}
    combinations = []
    for positive in true_accuracies:
        for negative in true_accuracies:
            pp, pn = powers[str(positive)], powers[str(negative)]
            combinations.append(dict(true_positive_accuracy=positive, true_negative_accuracy=negative,
                                     intersection_power_bounds=[max(0., pp+pn-1), min(pp, pn)],
                                     independence_reference=pp*pn))
    return dict(planned=planned, null_accuracy=null_accuracy, alpha=alpha,
                critical_successes=critical, class_power=powers, joint_power=combinations,
                scope="conditional planning assumptions only; dependence-agnostic intersection bounds; no guarantee of observed significance or true class accuracies")


def power_qualification(cfg=None):
    """Audit the prospective design under declared, unverified effect assumptions."""
    cfg = navigation_config(**(cfg or {}))
    positive = prospective_power(cfg["validation_seed_count"], cfg["positive_accuracy_threshold"], cfg["alpha"],
                                 [cfg["planning_positive_accuracy"]])
    negative = prospective_power(cfg["validation_seed_count"], cfg["negative_accuracy_threshold"], cfg["alpha"],
                                 [cfg["planning_negative_accuracy"]])
    pp, pn = next(iter(positive["class_power"].values())), next(iter(negative["class_power"].values()))
    lower = max(0., pp+pn-1)
    return dict(assumed_positive_class_accuracy=cfg["planning_positive_accuracy"],
                assumed_negative_class_accuracy=cfg["planning_negative_accuracy"],
                positive_class_power=pp, negative_class_power=pn,
                positive_critical_successes=positive["critical_successes"],
                negative_critical_successes=negative["critical_successes"],
                dependence_agnostic_joint_power_bounds=[lower, min(pp, pn)],
                target_joint_power=cfg["minimum_joint_power"],
                conditionally_qualified=bool(lower >= cfg["minimum_joint_power"]),
                reviewed_with_development=False,
                assumption_status="prospective class-accuracy assumptions require substantive development review; ten seeds and empirical prediction bounds do not establish these accuracies",
                scope="conditional sample-size justification, not a promise of significance; joint positive accuracy concerns all three queries, not each query separately")


def _class_accuracy(labels, threshold, confidence):
    n, yes, unknown = len(labels), sum(v is True for v in labels), sum(v is None for v in labels)
    return dict(n_planned=n, successes=yes, failures=sum(v is False for v in labels), unresolved=unknown,
                accuracy_bounds=[yes/n, (yes+unknown)/n],
                confidence_interval=probability_interval(yes, unknown, n, confidence),
                null_accuracy=threshold, conservative_exact_one_sided_p=exact_binomial_greater(yes, n, threshold),
                optimistic_exact_one_sided_p=exact_binomial_greater(yes+unknown, n, threshold))


def _coverage_state(observed_bounds, prediction_interval):
    """Coverage is known only when interval censoring settles containment."""
    if observed_bounds == [None, None] or prediction_interval == [None, None]:
        return None
    low, high = [-math.inf if observed_bounds[0] is None else observed_bounds[0],
                 math.inf if observed_bounds[1] is None else observed_bounds[1]]
    pred_low, pred_high = [-math.inf if prediction_interval[0] is None else prediction_interval[0],
                           math.inf if prediction_interval[1] is None else prediction_interval[1]]
    if pred_low <= low and high <= pred_high:
        return True
    if high < pred_low or low > pred_high:
        return False
    return None


def _prediction_coverage(frozen, indexed):
    result = []
    n = len(frozen["validation_seeds"])
    for candidate in frozen["development"]["candidates"]:
        key = candidate["candidate_id"]
        values = {metric: [] for metric in ("reach", "stability", "beta", "task")}
        for seed in frozen["validation_seeds"]:
            row = indexed.get((seed, key), {})
            info = _fitted_value(row, "information")
            bounds = dict(reach=horizon_log_bounds(row.get("horizon")),
                          stability=_scalar_bounds(1/info if _finite(info) and info > 0 else None),
                          beta=_scalar_bounds(_fitted_value(row, "beta")), task=_scalar_bounds(row.get("task_score")))
            for metric in values:
                values[metric].append(_coverage_state(bounds[metric], candidate["metrics"][metric]["new_seed_prediction_interval"]))
        # Report coverage for the endpoint actually used by the new protocol.
        if candidate.get("reach_prefix") is not None:
            for point in candidate["reach_prefix"]["scores"]:
                metric = f"reach_score_tau_{point['tau']:g}"
                values[metric] = []
                for seed in frozen["validation_seeds"]:
                    record = indexed.get((seed, key), {})
                    measured = {row["tau"]: row for row in (_prefix_rows(record) or [])}
                    bounds = measured.get(point["tau"], {}).get("simultaneous_interval", [None, None])
                    values[metric].append(_coverage_state(bounds, point["new_seed_prediction_interval"]) if _origin_measurement_resolved(record) else None)
            for req in frozen["requirements"]:
                if req["kind"] == "infeasible":
                    continue
                interval = _summary_reach_interval(candidate, req, "new_seed_prediction_interval")
                values[f"requested_prefix_{req['id']}_lower_bound"] = [
                    _bound_gate(_record_reach_bounds(indexed.get((seed, key), {}), req), interval[0])
                    if interval[0] is not None and _origin_measurement_resolved(indexed.get((seed, key), {})) else None
                    for seed in frozen["validation_seeds"]]
        metrics = {}
        for metric, labels in values.items():
            yes, unknown = sum(v is True for v in labels), sum(v is None for v in labels)
            metrics[metric] = dict(planned=n, covered=yes, outside=sum(v is False for v in labels), unresolved=unknown,
                                   coverage_bounds=[yes/n, (yes+unknown)/n],
                                   confidence_interval=probability_interval(yes, unknown, n, frozen["config"]["confidence"]))
        result.append(dict(candidate_id=key, metrics=metrics))
    return dict(candidates=result, scope="descriptive pointwise prediction coverage on all planned seeds; interval-censored overlap is unresolved; no extra confirmatory test")


def development_prediction_coverage(records, candidates, seeds, cfg=None, requirements=None):
    """Leave-one-seed-out diagnostic of the prediction-bound construction.

    Ten seeds cannot establish 95% population coverage. Folds overlap and this
    check does not repeat requirement design or selection; it is a development
    diagnostic, not an independent confirmatory test or an estimated power.
    """
    cfg = navigation_config(**(cfg or {}))
    records, seeds, requirements = list(records), list(seeds), list(requirements or [])
    if len(seeds) < 4:
        return dict(status="insufficient_development_seeds", n_planned=len(seeds), rows=[], candidates=[],
                    scope="leave-one-seed-out diagnostics require at least four development seeds")
    indexed = _records_by_key(records, candidates, seeds, complete=True)
    rows, buckets = [], {}
    for held_out in seeds:
        training_seeds = [seed for seed in seeds if seed != held_out]
        training = [row for row in records if row["seed"] != held_out]
        summaries = summarize_development(training, candidates, training_seeds, cfg)
        for summary in summaries["candidates"]:
            key = summary["candidate_id"]
            record = indexed[(held_out, key)]
            info = _fitted_value(record, "information")
            actual = dict(beta=_scalar_bounds(_fitted_value(record, "beta")),
                          stability=_scalar_bounds(1/info if _finite(info) and info > 0 else None))
            predictions = {metric: summary["metrics"][metric]["new_seed_prediction_interval"] for metric in actual}
            if summary.get("reach_prefix") is not None:
                observed_prefix = {row["tau"]: row for row in (_prefix_rows(record) or [])}
                for point in summary["reach_prefix"]["scores"]:
                    metric = f"reach_score_tau_{point['tau']:g}"
                    actual[metric] = observed_prefix.get(point["tau"], {}).get("simultaneous_interval", [None, None])
                    predictions[metric] = point["new_seed_prediction_interval"]
            else:
                actual["reach"] = horizon_log_bounds(record.get("horizon"))
                predictions["reach"] = summary["metrics"]["reach"]["new_seed_prediction_interval"]
            for req in requirements:
                if req["kind"] != "infeasible":
                    metric = f"requested_prefix_{req['id']}"
                    actual[metric] = _record_reach_bounds(record, req)
                    predictions[metric] = _summary_reach_interval(summary, req, "new_seed_prediction_interval")
            for metric, observed in actual.items():
                prediction = predictions[metric]
                state = (_bound_gate(observed, prediction[0]) if prediction[0] is not None
                         and _origin_measurement_resolved(record) else None)
                buckets.setdefault((key, metric), []).append(state)
                rows.append(dict(seed=held_out, candidate_id=key, metric=metric,
                                 training_seed_count=len(training_seeds), observed_interval=observed,
                                 prediction_interval=prediction, lower_bound_covered=state))
    summaries = []
    for (key, metric), states in sorted(buckets.items()):
        yes, unknown, n = sum(value is True for value in states), sum(value is None for value in states), len(states)
        summaries.append(dict(candidate_id=key, metric=metric, n_planned=n, covered=yes,
            below_bound=sum(value is False for value in states), unresolved=unknown,
            coverage_bounds=[yes/n, (yes+unknown)/n]))
    return dict(status="diagnostic_complete", n_planned=len(seeds), rows=rows, candidates=summaries,
        method="leave one complete paired training seed out; reconstruct the same pointwise prediction bounds on remaining seeds; test held-out lower-bound containment, keeping measurement uncertainty unresolved",
        scope="descriptive development check with overlapping folds; no binomial confidence interval, nominal 95% coverage guarantee, nested selection validation or automatic pass; the power and requirements review must inspect misses and seed variation")


def _categorical_fiber_report(frozen, indexed, fiber, requirement, comparison):
    """Additional requested-capability evidence, never a replacement score test."""
    cfg, seeds = frozen["config"], frozen["validation_seeds"]
    rows = []
    for seed in seeds:
        outcomes = {}
        for role in ("selected", "comparator", "anchor"):
            record = indexed.get((seed, fiber[f"{role}_candidate_id"]), dict(seed=seed))
            outcomes[role] = _conjunction([_common_admissibility(record, cfg),
                                           _prefix_reach_outcome(record, requirement)])
        rows.append(dict(seed=seed, **{f"{role}_prefix_attained": value for role, value in outcomes.items()},
                         both_prefix_attained=_conjunction([outcomes["selected"], outcomes["comparator"]]),
                         selected_and_anchor_prefix_attained=_conjunction([outcomes["selected"], outcomes["anchor"]])))
    def counts(field):
        values = [row[field] for row in rows]
        yes, unknown = sum(value is True for value in values), sum(value is None for value in values)
        return dict(n_planned=len(seeds), attained=yes, not_attained=sum(value is False for value in values),
            unresolved=unknown, empirical_probability_bounds=[yes/len(seeds), (yes+unknown)/len(seeds)],
            confidence_interval=probability_interval(yes, unknown, len(seeds), cfg["confidence"]))
    anchor = comparison["selected_vs_anchor"]
    return dict(contract=FIBER_CATEGORICAL_CONTRACT, requested_prefix=requirement["minimum_horizon"],
        rows=rows, both_prefix_attainment=counts("both_prefix_attained"),
        selected_and_anchor_prefix_attainment=counts("selected_and_anchor_prefix_attained"),
        matched_beta_stability_and_response=_conjunction([comparison["beta_equivalent"],
            comparison["stability_retained"], comparison["gain_difference"]["improvement"],
            anchor["beta_equivalent"], anchor["stability_retained"]]),
        selected_minus_comparator_score=deepcopy(comparison["reach_difference"]),
        continuous_secondary_supported=comparison["paired_secondary_supported"],
        automatic_joint_verdict=None,
        scope="both realizations must individually attain the requested measured prefix under the common origin/task conditions; not merely agree on success or failure; whole planned paired seeds, unresolved retained; attainment rate and unchanged paired beta/stability/response tests reported together without a newly invented rate threshold")


def _validation_fibers(frozen, indexed):
    requirements = {row["id"]: row for row in frozen["requirements"]}
    comparisons = []
    for selection in frozen["selections"]:
        fiber = selection.get("fiber")
        if not fiber or not fiber["informative"]:
            continue
        row = _paired_fiber_comparison(indexed, frozen["validation_seeds"], fiber["selected_candidate_id"],
                                       fiber["comparator_candidate_id"], requirements[selection["requirement_id"]], frozen["config"])
        row.update(requirement_id=selection["requirement_id"],
                   prespecified_secondary=(selection["requirement_id"] == frozen["fiber_protocol"]["prespecified_secondary_requirement_id"]),
                   selected_candidate_id=fiber["selected_candidate_id"], comparator_candidate_id=fiber["comparator_candidate_id"],
                   anchor_candidate_id=fiber["anchor_candidate_id"],
                   paired_secondary_supported=_conjunction([row["beta_equivalent"], row["reach_retained"],
                       row["stability_retained"], row["gain_difference"]["improvement"]]))
        # Preservation versus stage-one anchor is reported separately from the gain comparator.
        row["selected_vs_anchor"] = _paired_fiber_comparison(indexed, frozen["validation_seeds"],
            fiber["selected_candidate_id"], fiber["anchor_candidate_id"], requirements[selection["requirement_id"]], frozen["config"])
        anchor_check = row["selected_vs_anchor"]
        row["paired_secondary_supported"] = _conjunction([row["paired_secondary_supported"],
            anchor_check["beta_equivalent"], anchor_check["reach_retained"], anchor_check["stability_retained"]])
        if frozen.get("fiber_protocol", {}).get("categorical_secondary") is not None:
            row["categorical_secondary"] = _categorical_fiber_report(
                frozen, indexed, fiber, requirements[selection["requirement_id"]], row)
        comparisons.append(row)
    return dict(comparisons=comparisons,
        scope="frozen paired secondary contrasts; approximate pointwise whole-seed intervals, conditional on jointly resolved planned pairs with at least90% completion; all denominators and missing IDs retained; beta equivalence, reach/stability retention and response improvement are separate from the primary absolute-attainment test; no reselection or multiplicity-adjusted global fiber claim")


def _coordinate_errors(frozen, indexed):
    """Observed-minus-frozen-mean interval sets; never midpoint-impute a horizon."""
    rows = []
    for candidate in frozen["development"]["candidates"]:
        key = candidate["candidate_id"]
        for seed in frozen["validation_seeds"]:
            record = indexed.get((seed, key), {})
            info = _fitted_value(record, "information")
            observed = dict(reach=horizon_log_bounds(record.get("horizon")),
                            stability=_scalar_bounds(1/info if _finite(info) and info > 0 else None),
                            beta=_scalar_bounds(_fitted_value(record, "beta")),
                            task=_scalar_bounds(record.get("task_score")))
            errors = {}
            for metric, bounds in observed.items():
                predicted = candidate["metrics"][metric]["mean_interval"]
                low = bounds[0]-predicted[1] if bounds[0] is not None and predicted[1] is not None else None
                high = bounds[1]-predicted[0] if bounds[1] is not None and predicted[0] is not None else None
                errors[metric] = [low, high]
            rows.append(dict(seed=seed, candidate_id=key, observed_minus_frozen_mean_interval=errors))
    return dict(rows=rows, scope="descriptive interval arithmetic against frozen development mean coordinate intervals; all planned seed/candidate records; None denotes unbounded or unavailable endpoint, not zero error")


def _validation_lyapunov(frozen, indexed):
    records = [indexed.get((seed, candidate["candidate_id"]), dict(seed=seed, candidate_id=candidate["candidate_id"]))
               for seed in frozen["validation_seeds"] for candidate in frozen["candidates"]]
    result = freeze_comparators(frozen["development"], frozen["candidates"], records,
                               frozen["validation_seeds"], frozen["config"], frozen.get("lyapunov_review"),
                               nominate_lyapunov=False)["lyapunov"]
    result.pop("selected_candidate_id", None)
    result["frozen_selected_candidate_id"] = frozen["comparators"]["lyapunov"]["selected_candidate_id"]
    result["scope"] = "secondary descriptive fresh-validation crossing on frozen route, orientation and equivalence margin; all planned seeds; no reselection and no primary-test gate"
    return result


def _validation_bank_gain(frozen, indexed):
    cfg, seeds = frozen["config"], frozen["validation_seeds"]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    indices = rng.integers(0, len(seeds), (cfg["bootstrap_replicates"], len(seeds)))
    positive_ids = {s["selected_candidate_id"] for s in frozen["selections"] if s["predicted_feasible"]}
    rows = []
    for key in frozen["validation_response_candidate_ids"]:
        records = [indexed.get((seed, key), dict(seed=seed, candidate_id=key)) for seed in seeds]
        gain = _bank_gain(records, indices, cfg)
        gain.update(candidate_id=key, positive_selection=key in positive_ids,
                    task_retention=_retention_summary(records, cfg))
        rows.append(gain)
    return dict(candidates=rows, gain_floor=cfg["gain_floor"],
                all_positive_selection_gains_verified=_conjunction(r["verified"] for r in rows if r["positive_selection"]),
                required_for_dynamical_requirements_claim=True, primary_accuracy_test_component=False,
                scope="bank-level norm of the signed mean response vector conditional on jointly resolved planned responses, using paired planned-seed bootstrap weights; at least 90% must resolve, otherwise verification is unresolved; all counts and missing IDs retained; no unconditional mean-response claim; branch task retention is descriptive")


def _attainment_table(frozen, indexed, gain_report):
    """Apply identical requirements to each frozen selection, without extra tests."""
    choices = {(s["requirement_id"], "band"): s["selected_candidate_id"]
               for s in frozen["selections"] if s["selected_candidate_id"] is not None}
    for selection in frozen["selections"]:
        if selection["predicted_feasible"]:
            choices[(selection["requirement_id"], "stability_first_anchor")] = selection["anchor_candidate_id"]
            choices[(selection["requirement_id"], "reach_first")] = selection["reach_first_candidate_id"]
    for name, comparator in frozen["comparators"].items():
        if comparator["selected_candidate_id"] is not None:
            for req in frozen["requirements"]:
                choices[(req["id"], name)] = comparator["selected_candidate_id"]
    requirements = {r["id"]: r for r in frozen["requirements"]}
    table = []
    gains = {r["candidate_id"]: r for r in gain_report["candidates"]}
    for (req_id, selector), candidate in sorted(choices.items()):
        rows = [indexed.get((seed, candidate), {}) for seed in frozen["validation_seeds"]]
        labels = [requirement_outcome(row, requirements[req_id], frozen["config"]) for row in rows]
        common = [requirement_outcome(row, requirements[req_id], frozen["config"], include_band=False) for row in rows]
        band = [_band_constraints(row, frozen["config"]) for row in rows]
        n, yes, unknown = len(labels), sum(v is True for v in labels), sum(v is None for v in labels)
        common_yes, common_unknown = sum(v is True for v in common), sum(v is None for v in common)
        table.append(dict(requirement_id=req_id, selector=selector, candidate_id=candidate,
                          bank_gain_verified=gains.get(candidate, {}).get("verified"),
                          n_planned=n, attained=yes, violated=sum(v is False for v in labels), unresolved=unknown,
                          attainment_bounds=[yes/n, (yes+unknown)/n],
                          confidence_interval=probability_interval(yes, unknown, n, frozen["config"]["confidence"]),
                          reach_stability_task_attained=common_yes,
                          reach_stability_task_violated=sum(v is False for v in common),
                          reach_stability_task_unresolved=common_unknown,
                          reach_stability_task_attainment_bounds=[common_yes/n, (common_yes+common_unknown)/n],
                          reach_stability_task_confidence_interval=probability_interval(common_yes, common_unknown, n, frozen["config"]["confidence"]),
                          band_constraints_satisfied=sum(v is True for v in band),
                          band_constraints_violated=sum(v is False for v in band),
                          band_constraints_unresolved=sum(v is None for v in band)))
    return dict(rows=table,
                scope="descriptive origin attainment on all planned seeds: beta-domain endpoint plus companion reach/stability/task attainment under common conditions; per-seed band constraints contain only the upper beta margin; gain is separately verified across the bank, never per seed; no additional confirmatory test")


def _selection_diagnostics(frozen, indexed):
    """Separate a missed choice from seed-level infeasibility without reselection."""
    rows, summaries = [], []
    requirements = {req["id"]: req for req in frozen["requirements"]}
    for selection in frozen["selections"]:
        if not selection["predicted_feasible"]:
            continue
        counts = {key: 0 for key in ("selection_attains", "another_attains_selection_misses", "no_point_attains", "unresolved")}
        for seed in frozen["validation_seeds"]:
            outcomes = {candidate["candidate_id"]: requirement_outcome(
                indexed.get((seed, candidate["candidate_id"]), {}), requirements[selection["requirement_id"]], frozen["config"])
                for candidate in frozen["candidates"]}
            selected = outcomes[selection["selected_candidate_id"]]
            category = ("selection_attains" if selected is True else
                        "another_attains_selection_misses" if selected is False and any(value is True for value in outcomes.values()) else
                        "no_point_attains" if all(value is False for value in outcomes.values()) else "unresolved")
            counts[category] += 1
            rows.append(dict(seed=seed, requirement_id=selection["requirement_id"],
                selected_candidate_id=selection["selected_candidate_id"], category=category,
                attaining_candidate_ids=sorted(key for key, value in outcomes.items() if value is True),
                unresolved_candidate_ids=sorted(key for key, value in outcomes.items() if value is None)))
        summaries.append(dict(requirement_id=selection["requirement_id"], n_planned=len(frozen["validation_seeds"]), counts=counts))
    return dict(rows=rows, requirements=summaries,
        scope="descriptive four-way decomposition over the full measured chart under the same origin beta-band, task, stationarity, support, reach and stability endpoint; gain remains a bank-level condition, never a per-seed gate; an unknown selected outcome is not a known miss; no validation reselection or replacement of absolute primary attainment")


def evaluate_navigation(frozen, validation_records):
    """No reselection. Positive class is joint success at all three frozen choices.

    The negative class uses only the frozen nearest candidate. Whole-chart
    exclusion remains descriptive; no sampled witness can silently replace the
    chosen negative endpoint. Gain and branch retention are separate diagnostics.
    """
    validate_freeze(frozen)
    cfg, seeds, candidates = frozen["config"], frozen["validation_seeds"], frozen["candidates"]
    indexed = _records_by_key(validation_records, candidates, seeds, complete=False)
    prefix_mode = frozen.get("reach_endpoint") == "measured_prefix_score"
    for row in indexed.values():
        prefix = _prefix_rows(row)
        if prefix is not None:
            if not prefix_mode or [point["tau"] for point in prefix] != frozen["development"]["measured_prefix_grid"]:
                raise ValueError("validation measured-prefix recipe differs from the frozen endpoint")
        elif (prefix_mode and horizon_log_bounds(row.get("horizon")) != [None, None]):
            raise ValueError("cannot substitute legacy horizon measurements for the frozen measured-prefix endpoint")
    requirements = {r["id"]: r for r in frozen["requirements"]}
    negative = next(r for r in frozen["requirements"] if r["kind"] == "infeasible")
    negative_selection = next(s for s in frozen["selections"] if not s["predicted_feasible"])
    negative_candidate = negative_selection["negative_candidate_id"]
    results = []
    for seed in seeds:
        positive = {s["requirement_id"]: requirement_outcome(
                    indexed.get((seed, s["selected_candidate_id"]), {}), requirements[s["requirement_id"]], cfg)
                    for s in frozen["selections"] if s["predicted_feasible"]}
        negatives = {c["candidate_id"]: requirement_outcome(indexed.get((seed, c["candidate_id"]), {}), negative, cfg, include_band=False)
                     for c in candidates}
        excluded = [None if value is None else not value for value in negatives.values()]
        nearest = negatives[negative_candidate]
        results.append(dict(seed=seed, positive_requirements=positive, positive_class_success=_conjunction(positive.values()),
                            negative_candidate_attainment=negatives,
                            negative_primary_candidate_id=negative_candidate,
                            negative_class_success=None if nearest is None else not nearest,
                            full_chart_exclusion=_conjunction(excluded),
                            qualified_chart_exclusion=_conjunction(None if negatives[key] is None else not negatives[key]
                                                                  for key in negative_selection["qualified_candidate_ids"])))
    positive = _class_accuracy([r["positive_class_success"] for r in results], cfg["positive_accuracy_threshold"], cfg["confidence"])
    negative = _class_accuracy([r["negative_class_success"] for r in results], cfg["negative_accuracy_threshold"], cfg["confidence"])
    primary_p = max(positive["conservative_exact_one_sided_p"], negative["conservative_exact_one_sided_p"])
    gain_report = _validation_bank_gain(frozen, indexed)
    full_labels = [r["full_chart_exclusion"] for r in results]
    full_yes, full_unknown = sum(v is True for v in full_labels), sum(v is None for v in full_labels)
    return dict(contract=CONTRACT, scientific_interpretation="offline_joint_review",
                freeze_sha256=frozen["freeze_sha256"], seed_results=results,
                positive_class=positive, negative_class=negative,
                negative_primary_candidate_id=negative_candidate,
                full_chart_negative_descriptive=dict(n_planned=len(seeds), excluded=full_yes,
                    counterexample_observed=sum(v is False for v in full_labels), unresolved=full_unknown,
                    exclusion_bounds=[full_yes/len(seeds), (full_yes+full_unknown)/len(seeds)],
                    confidence_interval=probability_interval(full_yes, full_unknown, len(seeds), cfg["confidence"]),
                    qualified_candidate_ids=negative_selection["qualified_candidate_ids"],
                    unqualified_candidate_ids=negative_selection["unqualified_candidate_ids"],
                    rows=_negative_chart_rows(indexed, candidates, seeds,
                        next(r for r in frozen["requirements"] if r["kind"] == "infeasible"), negative_selection["qualified_candidate_ids"], cfg),
                    scope="descriptive common-domain origin exclusion over the entire chart, without the band's upper beta margin or gain constraint; all unqualified points and their resolved reach/stability witnesses remain visible; not the primary nearest-candidate endpoint or proof of global infeasibility"),
                validation_bank_gain=gain_report,
                coordinate_prediction_coverage=_prediction_coverage(frozen, indexed),
                coordinate_prediction_errors=_coordinate_errors(frozen, indexed),
                validation_lyapunov=_validation_lyapunov(frozen, indexed),
                attainment_table=_attainment_table(frozen, indexed, gain_report),
                selection_diagnostics=_selection_diagnostics(frozen, indexed),
                fiber_validation=_validation_fibers(frozen, indexed),
                primary=dict(test="intersection-union of exact one-sided binomial accuracy tests",
                             p_value=primary_p, alpha=cfg["alpha"], rejected=bool(primary_p <= cfg["alpha"]),
                             unresolved_assignment="adverse for inference only; original labels preserved",
                             planned_seeds=len(seeds), multiple_requirements_unit="one independent seed, all positive requirements jointly",
                             negative_unit="common-domain nonattainment at the frozen nearest candidate on the development-qualified chart; upper beta margin and gain are not negative-endpoint exclusion grounds",
                             benchmark=frozen["primary_benchmark"],
                             gain_scope="separate required bank-level verification for the dynamical-requirements claim; not a per-seed accuracy criterion"))
