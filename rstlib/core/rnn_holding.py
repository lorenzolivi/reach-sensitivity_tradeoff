"""Prospective acquisition-and-hold contract; no simulation dependencies."""

import math
import numpy as np

from rstlib.core.rnn_reach import exact_binomial_two_sided
from rstlib.core.rnn_response import (
    command_target, predict_outward, probability_interval, requirement_outcome, response_records,
)
from rstlib.core.strategy_comparison import select_strategies, truncated_pareto_symmetric_kl

HOLD_CONTRACT = "paired_acquisition_sustained_hold_task"
OFFLINE_REVIEW = "offline_joint_review"
LEGACY_INTERPRETATION = "automatic_claim_gates"


def offline_review(cfg):
    """Missing metadata preserves the interpretation of historical runs."""
    policy = cfg.get("scientific_interpretation", LEGACY_INTERPRETATION)
    if policy not in (OFFLINE_REVIEW, LEGACY_INTERPRETATION):
        raise ValueError("unknown scientific interpretation policy")
    return policy == OFFLINE_REVIEW


def enabled(cfg):
    return cfg.get("command_hold_blocks", 0) > 0


def budget_modes(name):
    # Off is independent of command rate/energy: both budgets use the same
    # archived autonomous trajectory, not a second deterministic replay.
    return ("on",) if name == "secondary" else ("off", "on")


def campaign_seeds(cfg, phase):
    count = cfg["selection_seeds"] if phase == "fit" else cfg["evaluation_seeds"]
    offset = 300000 if phase == "fit" else 1000000
    return [int(cfg["seed"] + offset + i*cfg.get("network_seed_stride", 1)) for i in range(count)]


def budget_config(cfg, multiplier):
    """Same P law and deadline; rate and squared-action allowance co-scale."""
    return {**cfg, "max_log_step": cfg["max_log_step"]*multiplier,
            "energy_budget": cfg["energy_budget"]*multiplier**2}


def freeze_predictions(bases, responses, cfg, *, select=select_strategies):
    """Freeze the fit-bank nominations, kernels and budgets from measured rows."""
    paired = response_records(responses, cfg["probe_log_step"], cfg)
    models, candidates = {}, []
    needed = math.ceil(cfg["selection_seeds"]*cfg["minimum_preparation_fraction"])
    for index, eta in enumerate(cfg["control_values"]):
        base = [r for r in bases if r["control_index"] == index]
        curves = {s: [next((r for r in paired if r["seed"] == s and r["control_index"] == index
                            and r["elapsed_updates"] == t), None) for t in cfg["response_times"]]
                  for s in [r["seed"] for r in base]}
        complete = [v for v in curves.values() if all(r is not None and r["valid"] for r in v)]
        gains = np.array([[r["gain"] for r in v] for v in complete])
        drifts = np.array([[r["drift"] for r in v] for v in complete])
        usable = len(complete) >= needed
        aggregate = np.median
        models[str(index)] = dict(times=cfg["response_times"], n_complete=len(complete),
                                 n_planned=cfg["selection_seeds"], usable=usable,
                                 gains=aggregate(gains,axis=0).tolist() if usable else None,
                                 drifts=aggregate(drifts,axis=0).tolist() if usable else None,
                                 aggregation="median",
                                 seed_gains=gains.tolist(), seed_drifts=drifts.tolist(),
                                 scope="finite-window local linear response; not a certified stationary gain")
        valid = [r for r in base if r["valid"]]
        beta = np.mean([r["beta_hat"] for r in valid]) if valid else float("nan")
        lcb = float("nan")
        if usable:
            rng = np.random.default_rng(cfg["seed"]+index)
            draws = np.median(rng.choice(gains[:, -1], (cfg["bootstrap"], len(gains))), axis=1)
            lcb = -float(np.quantile(draws, cfg["confidence"]))
        candidates.append(dict(control_index=index, control_value=eta, beta=float(beta),
                               reach=1/beta if beta > 0 else 0,
                               fisher_information=float(np.mean([r["fitted_fisher_information"] for r in valid])) if valid else float("nan"),
                               task_score_selection=float(np.mean([r["task_score"] for r in valid])) if valid else float("nan"),
                               steerability_lcb=lcb,
                               instrument_valid=len(valid) >= needed and usable,
                               gain_scope="finite_time_directional_proxy_not_full_RSB_certificate",
                               reach_scope="analytic_nomination_proxy; independent lag probe reported separately"))
    selection = select(candidates, {**cfg, "allow_diagnostic_selection": False})
    selection.update(nomination_available=selection.get("fisher") is not None and selection.get("rsb") is not None,
                     selection_certified=False,
                     scope="selection-rule nominations using finite-time proxies, not stationary RSB certification")
    requirements = []
    for requirement in cfg["response_requirements"]:
        predictions = []
        for index in range(len(cfg["control_values"])):
            outcomes = [requirement_outcome(r, requirement) for r in bases if r["control_index"] == index]
            yes = sum(x is True for x in outcomes)
            unknown = cfg["selection_seeds"] - sum(x is not None for x in outcomes)
            predictions.append(dict(control_index=index, lower_probability=yes/cfg["selection_seeds"],
                                    upper_probability=(yes+unknown)/cfg["selection_seeds"],
                                    confidence_interval=probability_interval(yes, unknown, cfg["selection_seeds"], cfg["confidence"]),
                                    n_unknown=unknown, n_planned=cfg["selection_seeds"]))
        chosen = max(predictions, key=lambda r: (r["lower_probability"], -r["control_index"]))
        requirements.append(dict(requirement=requirement, predictions=predictions, chosen_control=chosen["control_index"]))
    result = dict(selection=selection, models=models, requirements=requirements,
                  frozen_before_validation=True, external_target_placement_tested=False)
    result["command_budgets"] = budget_schedule(result, cfg)
    return result


def budget_schedule(frozen, cfg):
    """Fit-bank-only choice; no validation seed or outcome can tune a budget.

    Qualification concerns the point forecast, not a guarantee. The complete
    candidate list and predictions are frozen, including an unsuccessful search.
    """
    result = dict(primary=dict(multiplier=1.0), secondary=None, candidates=[],
                  selection_rule="smallest_multiplier_predicting_both_acquisitions_with_margin",
                  frozen_before_validation=True)
    if not frozen["selection"].get("nomination_available"):
        result["status"] = "selection_unresolved"
        return result
    for multiplier in cfg["secondary_budget_multipliers"]:
        test_cfg = budget_config(cfg, multiplier)
        predictions = {}
        for strategy in ("rsb", "fisher"):
            point = frozen["selection"][strategy]
            model = frozen["models"][str(point["control_index"])]
            beta, eta = point["beta"], point["control_value"]
            target = command_target(beta, cfg)
            trace = (predict_outward(beta, target, eta, model["times"], model["gains"],
                                     model["drifts"], test_cfg) if model["usable"] and target else [])
            arrival = arrival_endpoint(trace, cfg)
            predictions[strategy] = dict(target_beta=target, origin_beta=beta,
                                         trace=trace, **arrival)
        qualifies = all(p["event"] is True and p["time_blocks"] <=
                        cfg["blocks_per_phase"]-cfg["prediction_margin_blocks"]
                        for p in predictions.values())
        candidate = dict(multiplier=float(multiplier), qualified=qualifies, predictions=predictions)
        result["candidates"].append(candidate)
        if qualifies and result["secondary"] is None:
            result["secondary"] = candidate
    result["status"] = "qualified" if result["secondary"] else "secondary_forecast_unresolved"
    return result


def finite(value):
    return value is not None and np.isfinite(value)


def observation_state(row, target, cfg):
    """A certified finite departure is an outcome; missing data are not.

    The MLE hitting the lower/upper reporting limit implies a one-sided
    fitted-section bound. Only when that entire bound misses the target
    tolerance does it establish regime loss. Population inadequacy, turnover,
    family distance and non-finite values alone establish no such event.
    """
    if not finite(target) or target <= 0 or not row.get("optimizer_state_complete", True):
        return "unresolved"
    if row.get("valid", True) and finite(row.get("symmetric_kl")):
        return "inside" if row["symmetric_kl"] <= cfg["epsilon_kl"] else "outside"
    beta = row.get("beta_hat")
    if row.get("numerical_failure") == "beta_unresolved" and finite(beta):
        edge = (cfg["beta_resolution_floor"] if beta <= cfg["beta_resolution_floor"] else
                cfg["beta_fit_upper"] if beta >= cfg["beta_fit_upper"] else None)
        target_other_side = edge is not None and ((beta <= edge < target) or (target < edge <= beta))
        if target_other_side and truncated_pareto_symmetric_kl(
                edge, target, cfg["tau_min"], cfg["tau_max"]) > cfg["epsilon_kl"]:
            return "regime_lost"
    return "unresolved"


def arrival_endpoint(rows, cfg):
    """Two consecutive observed hits; later failure cannot erase acquisition."""
    deadline = cfg["blocks_per_phase"]
    by = {int(r["block"]): r for r in rows}
    states = [by.get(b, {}).get("observation_status", "inside" if
              finite(by.get(b, {}).get("symmetric_kl")) and
              by[b]["symmetric_kl"] <= cfg["epsilon_kl"] else "outside" if
              finite(by.get(b, {}).get("symmetric_kl")) else "unresolved")
              for b in range(1, deadline+1)]
    for i in range(1, deadline):
        if states[i-1:i+1] == ["inside", "inside"]:
            # A gap before the first observed hit leaves its *first* time unknown.
            exact_time = "unresolved" not in states[:i+1]
            return dict(event=True, time_blocks=i+1, time_exact=exact_time,
                        status="acquired" if exact_time else "acquired_by_observed_time")
    if "unresolved" in states:
        return dict(event=None, time_blocks=None, time_exact=False, status="measurement_unresolved")
    return dict(event=False, time_blocks=deadline, time_exact=True, status="right_censored")


def conjunction(values):
    return False if any(v is False for v in values) else None if any(v is None for v in values) else True


def joint_endpoint(rows, base, cfg):
    """Fixed post-deadline hold, all sampled blocks; primary short task.

    A known hold/task violation resolves joint failure even with another
    missing block. Neither complete-case filtering nor turnover exclusion.
    """
    arrival = arrival_endpoint(rows, cfg)
    by = {int(r["block"]): r for r in rows}
    hold = [by.get(b) for b in range(cfg["blocks_per_phase"]+1,
                                   cfg["blocks_per_phase"]+cfg["command_hold_blocks"]+1)]
    states = [r.get("observation_status", "unresolved") if r else "unresolved" for r in hold]
    maintenance = conjunction([True if s == "inside" else False if s in ("outside", "regime_lost")
                               else None for s in states])
    nominal = base.get("task_score")
    task_values = [r.get("short_score") if r else None for r in hold]
    # A fixed absolute requirement plus retention of the same seed's origin.
    threshold = max(cfg["task_min_score"], nominal-cfg["task_retention_margin"]) if finite(nominal) else None
    task = conjunction([bool(v >= threshold) if finite(v) and threshold is not None else None for v in task_values])
    nominal_ok = bool(nominal >= cfg["task_min_score"]) if finite(nominal) and base.get("valid") else None
    return dict(acquisition_event=arrival["event"], acquisition_blocks=arrival["time_blocks"],
                acquisition_status=arrival["status"], acquisition_time_exact=arrival["time_exact"],
                hold_success=maintenance, hold_task_success=task, nominal_requirement=nominal_ok,
                joint_success=conjunction([nominal_ok, arrival["event"], maintenance, task]),
                hold_observed=sum(s != "unresolved" for s in states),
                hold_inside=sum(s == "inside" for s in states),
                regime_lost_blocks=sum(s == "regime_lost" for s in states),
                hold_task_threshold=threshold)


def paired_joint_power(n, missing, p_rsb=.8, p_fisher=.2, alpha=.05):
    """Exact planning power with fixed adverse missing pairs.

    Rates are JOINT acquisition/hold/task success assumptions, not acquisition
    rates. Independence within a pair is only a planning assumption.
    """
    if not 0 <= missing <= n:
        raise ValueError("invalid planned missing count")
    m = n-missing
    qb, qc = p_rsb*(1-p_fisher), p_fisher*(1-p_rsb)
    power = 0.0
    for b in range(m+1):
        for c in range(m+1-b):
            if b > c+missing and exact_binomial_two_sided(b, b+c+missing) < alpha:
                probability = (math.comb(m, b)*math.comb(m-b, c)*qb**b*qc**c*
                               (1-qb-qc)**(m-b-c))
                power += probability
    return dict(planned_pairs=n, adverse_missing_pairs=missing, joint_rsb_rate=p_rsb,
                joint_fisher_rate=p_fisher, power=float(power), alpha=alpha,
                assumptions="independent joint outcomes within pairs; fixed adverse missing pairs; not a guarantee")
