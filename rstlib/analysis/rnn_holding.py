"""Artifact-only inference for the current acquisition-and-hold endpoint (Experiment 2)."""

import hashlib
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rstlib.core import rnn_holding as contract
from rstlib.core.campaign_provenance import replay_audit
from rstlib.core.io_utils import write_json, write_csv
from rstlib.core.measurement import truncated_pareto_fisher
from rstlib.core.rnn_command import tail_mass_field
from rstlib.core.rnn_reach import acquisition_contrast, acquisition_missing_sensitivity
from rstlib.core.rnn_response import CONTRACT, probability_interval, response_records, requirement_outcome, action, predict_outward


def replay_equal(actual, archived, epsilon_kl):
    """Allow cross-platform float roundoff, never a changed forecast decision."""
    if isinstance(actual, dict) and isinstance(archived, dict):
        if actual.keys() != archived.keys():
            return False
        if "symmetric_kl" in actual:
            a, b = actual["symmetric_kl"], archived["symmetric_kl"]
            if contract.finite(a) and contract.finite(b) and (a <= epsilon_kl) != (b <= epsilon_kl):
                return False
        return all(replay_equal(actual[k], archived[k], epsilon_kl) for k in actual)
    if isinstance(actual, list) and isinstance(archived, list):
        return len(actual) == len(archived) and all(
            replay_equal(a, b, epsilon_kl) for a, b in zip(actual, archived))
    if isinstance(actual, bool) or isinstance(archived, bool):
        return type(actual) is type(archived) and actual == archived
    if isinstance(actual, int) or isinstance(archived, int):
        return type(actual) is type(archived) and actual == archived
    if isinstance(actual, float) or isinstance(archived, float):
        return (isinstance(actual, (int, float)) and isinstance(archived, (int, float))
                and math.isfinite(actual) and math.isfinite(archived)
                and math.isclose(actual, archived, rel_tol=1e-12, abs_tol=1e-14))
    return type(actual) is type(archived) and actual == archived


def archived_command_forecast(prediction_file, base, control_value, model, cfg, mode,
                              *, has_observations):
    """Replay any frozen forecast, including a branch prevented from starting.

    A failure on an earlier branch can leave this branch without observations
    even though its target and forecast were already archived. Only an absent
    archive makes the forecast unavailable; observed paths require an archive.
    """
    if not prediction_file.exists():
        if has_observations:
            raise ValueError("observed command path lacks its frozen forecast")
        return None, dict(event=None, time_blocks=None, status="unavailable")
    data = json.loads(prediction_file.read_text())
    target = data["target_beta"]
    if not data["frozen_before_branches"] or not replay_equal(
            target, command_target_from_base(base, cfg), cfg["epsilon_kl"]):
        raise ValueError("target is not frozen from its own origin")
    trace = (predict_outward(base["beta_hat"], target, math.exp(math.log(control_value)),
                             model["times"], model["gains"], model["drifts"], cfg,
                             mode == "on") if model["usable"] and target else [])
    if not replay_equal(trace, data["predictions"][mode], cfg["epsilon_kl"]):
        raise ValueError("seed forecast differs from its frozen response model")
    return target, contract.arrival_endpoint(data["predictions"][mode], cfg)


def sample_summary(values, cfg, *, median=False, salt=0):
    planned = len(values)
    x = np.array([float(v) for v in values if contract.finite(v)])
    result = dict(n_planned=planned, n_observed=len(x), estimate=None, interval=None,
                  statistic="median" if median else "mean", scope="observed seeds; unknowns retained separately")
    if len(x):
        reducer = np.median if median else np.mean
        result["estimate"] = float(reducer(x))
        if len(x) > 1:
            rng = np.random.default_rng(cfg["seed"]+salt)
            draws = reducer(rng.choice(x, (cfg["bootstrap"], len(x))), axis=1)
            alpha = 1-cfg["confidence"]
            result["interval"] = np.quantile(draws, [alpha/2,1-alpha/2]).tolist()
    return result


def binary_summary(values, cfg):
    yes = sum(v is True for v in values)
    unknown = sum(v is None for v in values)
    return dict(successes=yes, unknown=unknown, planned=len(values),
                observed_failures=len(values)-yes-unknown,
                probability_bounds=[yes/len(values), (yes+unknown)/len(values)],
                confidence_interval=probability_interval(yes, unknown, len(values), cfg["confidence"]))


def contrast(endpoints, seeds, budget, field, cfg, mode="on"):
    pairs = []
    for seed in seeds:
        r, f = [endpoints.get((budget, seed, s, mode), {}) for s in ("rsb", "fisher")]
        pairs.append(dict(seed=seed, rsb_event=r.get(field), fisher_event=f.get(field),
                          rsb_time=r.get("acquisition_blocks") or cfg["blocks_per_phase"],
                          fisher_time=f.get("acquisition_blocks") or cfg["blocks_per_phase"]))
    alpha = 1-cfg["confidence"]
    result = acquisition_contrast(pairs)
    # Event contrast is valid for the joint binary endpoint; a time contrast on
    # that event has no interpretation and is not reported as such.
    for key in ("rsb_faster", "fisher_faster", "time_exact_two_sided_p"):
        result.pop(key, None)
    review = contract.offline_review(cfg)
    registered_primary = budget == "primary" and field == "joint_success" and mode == "on"
    result["missing_outcome_sensitivity"] = acquisition_missing_sensitivity(
        pairs, alpha if not review or registered_primary else None)
    required = max(cfg["minimum_evaluation_seeds"], math.ceil(len(seeds)*cfg["minimum_evaluation_reliability_fraction"]))
    if review:
        result.update(n_unknown=result["n_planned"]-result["n_resolved"],
                      observed_pair_fraction=result["n_resolved"]/result["n_planned"],
                      scope="paired exact two-sided test on observed event pairs, with all planned pairs and missing-assignment sensitivity reported; the registered primary criterion is audited separately, not interpreted as a scientific verdict")
        if registered_primary:
            sensitivity = result["missing_outcome_sensitivity"]
            complete = result["n_resolved"] >= required
            met = complete and sensitivity["supported_for_every_assignment"]
            result["required_resolved"] = required
            result["registered_criterion"] = dict(
                registered_on="2026-09-27", status="met" if met else "not_met",
                basis="registered_full_sample_size" if len(seeds) == 24 and required == 22 and math.isclose(alpha, .05)
                      else "configured_size_analogue",
                n_planned=len(seeds), n_resolved=result["n_resolved"], required_resolved=required,
                resolution_requirement_met=complete, alpha=alpha,
                rsb_favored_under_every_assignment=sensitivity["minimum_discordance_advantage"] > 0,
                worst_case_two_sided_p=sensitivity["worst_case_two_sided_p"],
                all_assignment_test_met=sensitivity["supported_for_every_assignment"],
                scope="Audit of the September 27 primary joint-endpoint rule; neither a scientific conclusion nor a gate suppressing other evidence. The registered full design uses 24 planned pairs, at least 22 resolved, and alpha=0.05.")
    else:
        result.update(required_resolved=required, reliability_passed=result["n_resolved"] >= required)
        result["supported"] = bool(result["reliability_passed"] and
                                   result["missing_outcome_sensitivity"]["supported_for_every_assignment"])
        result["scope"] = "paired exact two-sided event test; primary also requires reliability and every missing-outcome assignment"
    result["pairs"] = pairs
    return result


def interpretation_metadata(cfg):
    if contract.offline_review(cfg):
        return dict(scientific_interpretation=contract.OFFLINE_REVIEW,
                    interpretation_status="awaiting_joint_offline_review",
                    interpretation_scope="Estimates, intervals, tests and missing-outcome sensitivity are evidence for joint offline interpretation, not an automatic scientific verdict. The September 27 primary criterion is retained as a labelled audit. Operational endpoint definitions and fit-bank selection rules specify the experiment, not its conclusion.")
    return dict(highest_supported_claim="unresolved")


def selection_rationale(selection, cfg):
    """Explain the frozen design decisions without certifying their science."""
    return dict(
        timing="Fit-bank measurements only; choices are frozen before fresh validation networks and command outcomes.",
        common_requirements=dict(beta_interval=[0, 1], beta_interval_open=True,
            task_min_score=cfg["task_min_score"],
            fit_seed_fraction=cfg["minimum_preparation_fraction"]),
        fisher_rule="Maximize fitted tail-family Fisher curvature on the common candidate set; break ties by smaller beta, then smaller control index.",
        rsb_rule="Maximize the analytic reach proxy 1/beta among common candidates meeting the declared curvature cap, directional-gain lower-bound floor and upper-beta margin; then use the declared tie-breaks.",
        rsb_requirements=dict(fisher_information_cap=cfg["fisher_information_cap"],
            directional_gain_lcb_floor=cfg["steerability_floor"],
            beta_upper=1-cfg["upper_beta_margin"], confidence=cfg["confidence"]),
        selected_indices={s: selection[s]["control_index"] if selection.get(s) else None
                          for s in ("fisher", "rsb")},
        scope="These are two competing operating-point prescriptions, not scientific acceptance gates. The thresholds express declared design requirements, not fitted evidence of optimality. The gain is a finite-time directional proxy, the curvature is model-based, and the reach objective is a nomination proxy checked separately by the kernel probe. No fallback point is substituted if a prescription has no candidate.")


def analyze(run_dir):
    # Shared readers and audits preserve the archived measurement contract.
    from rstlib.analysis.plot_rnn_response import rows, failure_audit, kernel_contrasts, passive_comparison, population_audit, optimizer_rate_diagnostics, training_safeguard_diagnostics
    p = Path(run_dir)
    cfg = json.loads((p/"resolved_config.json").read_text())
    summary = json.loads((p/"summary.json").read_text())
    if (cfg.get("command_primary_contract") != contract.HOLD_CONTRACT or
            summary.get("workflow_contract") != CONTRACT or summary["status"] not in ("complete", "fit_incomplete")):
        raise ValueError("not a completed acquisition-and-hold campaign")
    audit = failure_audit(p, cfg, summary)
    base_result = dict(simulation_status=summary["status"], numerical_failures=audit,
                       population_audit=population_audit(p, cfg),
                       optimizer_rate_diagnostics=optimizer_rate_diagnostics(p, cfg),
                       training_safeguard_diagnostics=training_safeguard_diagnostics(p, cfg),
                       optimizer_updates=summary["optimizer_updates"], **interpretation_metadata(cfg),
                       contract=contract.HOLD_CONTRACT, replay_audit=replay_audit(p))
    if summary["status"] == "fit_incomplete":
        return base_result
    frozen_path = p/"frozen_predictions.json"
    if hashlib.sha256(frozen_path.read_bytes()).hexdigest() != summary["frozen_predictions_sha256"]:
        raise ValueError("frozen predictions changed after evaluation")
    frozen = json.loads(frozen_path.read_text())
    if not frozen["frozen_before_validation"] or not frozen["command_budgets"]["frozen_before_validation"]:
        raise ValueError("budgets and predictions must precede validation")
    # Reconstruct budget selection using only the archived fit-bank model.
    if not replay_equal(contract.budget_schedule(frozen, cfg), frozen["command_budgets"], cfg["epsilon_kl"]):
        raise ValueError("frozen command budget does not follow the declared fit-only rule")
    origins = rows(p/"validation_origins.csv")
    fit = rows(p/"fit_origins.csv")
    seeds = contract.campaign_seeds(cfg, "validation")
    for phase, records in (("fit", fit), ("validation", origins)):
        expected = {(i, s) for i in range(len(cfg["control_values"])) for s in contract.campaign_seeds(cfg, phase)}
        if len(records) != len(expected) or {(int(r["control_index"]), int(r["seed"])) for r in records} != expected:
            raise ValueError("origin denominator differs from the planned grid")
    bases = {(int(r["control_index"]), int(r["seed"])): r for r in origins}
    budgets = ["primary"] + (["secondary"] if frozen["command_budgets"]["secondary"] else [])
    selected = {s: frozen["selection"].get(s) for s in ("rsb", "fisher")}
    expected = {(b, seed, s, mode) for b in budgets for seed in seeds
                for s in selected if selected[s] is not None for mode in contract.budget_modes(b)}
    trials, timeline = rows(p/"trials.csv"), rows(p/"timeline.csv")
    key = lambda r: (r["command_budget"], int(r["seed"]), r["strategy"], r["controller_mode"])
    if len(trials) != len(expected) or {key(r) for r in trials} != expected:
        raise ValueError("trial denominator differs from the planned budget/seed grid")
    count = cfg["blocks_per_phase"]+cfg["command_hold_blocks"]
    seen, endpoints, predictions, losses, diagnostics = set(), {}, [], {}, []
    by_trial = {key(r): r for r in trials}
    for row in timeline:
        identity = key(row)+(int(row["block"]),)
        if identity in seen or key(row) not in expected or not 1 <= row["block"] <= count:
            raise ValueError("duplicate or unplanned command observation")
        seen.add(identity)
    expected_spectra = set()
    for k in sorted(expected):
        b, seed, strategy, mode = k
        trial = by_trial[k]
        base = bases[(int(selected[strategy]["control_index"]), seed)]
        local = sorted((r for r in timeline if key(r) == k), key=lambda r: r["block"])
        if [r["block"] for r in local] != list(range(1,len(local)+1)):
            raise ValueError("command observations are not a consecutive prefix")
        if trial.get("failure_id"):
            matches = [f for f in audit["failures"] if f["failure_id"] == trial["failure_id"]]
            if len(matches) != 1 or matches[0]["seed"] != seed or matches[0]["control_index"] != selected[strategy]["control_index"]:
                raise ValueError("unavailable path lacks matching numerical failure")
        elif len(local) != count:
            raise ValueError("missing command blocks without numerical failure")
        prediction_file = p/"commands"/b/f"target_{strategy}_{seed}.json"
        multiplier = 1.0 if b == "primary" else frozen["command_budgets"]["secondary"]["multiplier"]
        policy = contract.budget_config(cfg,multiplier)
        model=frozen["models"][str(selected[strategy]["control_index"])]
        target, forecast = archived_command_forecast(
            prediction_file, base, selected[strategy]["control_value"], model, policy,
            mode, has_observations=bool(local))
        beta,z,spent = base["beta_hat"],math.log(selected[strategy]["control_value"]),0.0
        for row in local:
            if row["target_beta"] != target or row["observation_status"] != contract.observation_state(row, target, cfg):
                raise ValueError("command target or observation classification disagrees")
            a=action(beta,target if target else float("nan"),z,spent,policy,mode == "on")
            z,spent=z+a,spent+a*a
            if not np.allclose([row["action"],row["log_eta"],row["control_energy"]],[a,z,spent],rtol=1e-10,atol=1e-12):
                raise ValueError("command trace violates the frozen controller or budget")
            beta=row["beta_hat"]
            expected_spectra.add(p/"commands"/b/f"seed{seed}_{strategy}_{mode}_block{int(row['block'])}.npz")
        endpoint = contract.joint_endpoint(local, base, cfg)
        for field, value in endpoint.items():
            if trial.get(field) != value:
                raise ValueError(f"persisted endpoint disagrees with observations: {field}")
        endpoints[k] = endpoint
        predictions.append(dict(command_budget=b, seed=seed, strategy=strategy, controller_mode=mode,
            predicted=forecast, observed_event=endpoint["acquisition_event"],
            observed_blocks=endpoint["acquisition_blocks"], time_exact=endpoint["acquisition_time_exact"],
            error_blocks=endpoint["acquisition_blocks"]-forecast["time_blocks"]
                if endpoint["acquisition_event"] is True and endpoint["acquisition_time_exact"] and forecast["event"] is True else None))
        loss = [r.get("symmetric_kl") for r in local]
        losses[k] = float(np.mean(loss)) if len(loss) == count and all(contract.finite(v) for v in loss) else None
        diagnostics.append(dict(command_budget=b, seed=seed, strategy=strategy, controller_mode=mode,
            mean_family_ks=float(np.mean([r["family_ks"] for r in local if contract.finite(r.get("family_ks"))]))
                if any(contract.finite(r.get("family_ks")) for r in local) else None,
            mean_tail_mass=float(np.mean([r[tail_mass_field(cfg)] for r in local if contract.finite(r.get(tail_mass_field(cfg)))]))
                if any(contract.finite(r.get(tail_mass_field(cfg))) for r in local) else None,
            regime_lost_blocks=sum(r["observation_status"] == "regime_lost" for r in local),
            unresolved_blocks=sum(r["observation_status"] == "unresolved" for r in local)))
        diagnostics[-1]["turnover_flags"] = sum(contract.finite(r.get("population_turnover_fraction")) and
            r["population_turnover_fraction"] > cfg["transition_turnover_threshold"] for r in local)
    actual = set((p/"commands").rglob("seed*_block*.npz"))
    if (actual != expected_spectra or not summary["artifact_contract"]["archive_consistent"] or
            summary["artifact_contract"]["n_expected_block_spectra"] != len(timeline)):
        raise ValueError("command spectra and timeline are inconsistent")
    # This is an explicit shared off reference, not new data or a second trial.
    if "secondary" in budgets:
        for seed in seeds:
            for s in ("rsb", "fisher"):
                if ("primary",seed,s,"off") in endpoints:
                    endpoints[("secondary",seed,s,"off")] = endpoints[("primary",seed,s,"off")]
                    losses[("secondary",seed,s,"off")] = losses[("primary",seed,s,"off")]
    contrasts, rates, secondary_kl = {}, {}, {}
    for b in budgets:
        contrasts[b] = {field: contrast(endpoints, seeds, b, field, cfg) for field in
                        ("joint_success", "acquisition_event", "hold_success", "hold_task_success")}
        rates[b] = {f"{s}_{mode}": {field: binary_summary([endpoints.get((b, seed, s, mode), {}).get(field)
                        for seed in seeds], cfg) for field in
                        ("joint_success", "acquisition_event", "hold_success", "hold_task_success")}
                    for s in ("rsb", "fisher") for mode in ("off", "on")}
        did = []
        benefits = {s: [] for s in ("rsb", "fisher")}
        for seed in seeds:
            for s in benefits:
                off, on = losses.get((b,seed,s,"off")), losses.get((b,seed,s,"on"))
                benefits[s].append(off-on if contract.finite(off) and contract.finite(on) else None)
            r,f = benefits["rsb"][-1],benefits["fisher"][-1]
            did.append(r-f if contract.finite(r) and contract.finite(f) else None)
        secondary_kl[b] = dict(difference_in_differences=sample_summary(did,cfg),
                               benefits={s: sample_summary(v,cfg) for s,v in benefits.items()})
    primary = contrasts["primary"]["joint_success"]
    diagnostic_intervals = []
    for b in budgets:
        for s in ("rsb", "fisher"):
            for mode in ("off", "on"):
                local = {r["seed"]:r for r in diagnostics if (r["command_budget"],r["strategy"],r["controller_mode"]) == (b,s,mode)}
                diagnostic_intervals.append(dict(command_budget=b,strategy=s,controller_mode=mode,
                    **{field:sample_summary([local.get(seed,{}).get(field) for seed in seeds],cfg)
                       for field in ("mean_family_ks","mean_tail_mass","regime_lost_blocks","unresolved_blocks","turnover_flags")}))
    paired_responses = response_records(rows(p/"fit_responses.csv"), cfg["probe_log_step"], cfg)
    physics = []
    for i,eta in enumerate(cfg["control_values"]):
        local = [r for r in fit if r["control_index"] == i]
        r = dict(control_index=i, control_value=eta)
        for field in ("beta_hat", "tau_q95", "empirical_tilt_information", "fitted_fisher_information", "variance_ratio", "family_ks"):
            r[field] = sample_summary([v.get(field) if v.get("valid") else None for v in local],cfg,salt=i)
        responses = [v for v in paired_responses if v["control_index"] == i and v["elapsed_updates"] == max(cfg["response_times"])]
        r["gain"] = sample_summary([v.get("gain") if v["valid"] else None for v in responses],cfg,median=True,salt=i)
        physics.append(r)
    control_indices = tuple(selected[s]["control_index"] if selected[s] else None for s in ("rsb", "fisher"))
    reach = kernel_contrasts(rows(p/"kernel_curves.csv"), cfg, control_indices=control_indices)
    heldout = response_records(rows(p/"validation_responses.csv"),
                               cfg["probe_log_step"]*cfg["validation_probe_scale"],cfg)
    passive = []
    for row in heldout:
        model=frozen["models"][str(int(row["control_index"]))]
        base=bases[(int(row["control_index"]),int(row["seed"]))]
        prediction=None
        if model["usable"] and contract.finite(base["beta_hat"]):
            i=model["times"].index(row["elapsed_updates"])
            center=base["beta_hat"]+model["drifts"][i]
            if cfg["beta_resolution_floor"] < center < cfg["beta_fit_upper"]:
                prediction=.5*truncated_pareto_fisher(center,cfg["tau_min"],cfg["tau_max"])*(
                    model["gains"][i]*cfg["probe_log_step"]*cfg["validation_probe_scale"])**2
        passive.append(dict(row,predicted_motion=prediction,
            prediction_error=row["measured_motion"]-prediction if row["valid"] and prediction is not None else None))
    navigation=[]
    for entry in frozen["requirements"]:
        for prediction in entry["predictions"]:
            values=[requirement_outcome(bases[(prediction["control_index"],s)],entry["requirement"]) for s in seeds]
            navigation.append(dict(name=entry["requirement"]["name"],control_index=prediction["control_index"],
                                   frozen_prediction=prediction,realized=binary_summary(values,cfg)))
    response_curves=[]
    for phase,records,planned in (("fit",paired_responses,cfg["selection_seeds"]), ("validation",heldout,cfg["evaluation_seeds"])):
        for i in range(len(cfg["control_values"])):
            for t in cfg["response_times"]:
                local={r["seed"]:r for r in records if r["control_index"] == i and r["elapsed_updates"] == t}
                if not local: continue
                response_curves.append(dict(phase=phase,control_index=i,elapsed_updates=t,
                    quantities={field:sample_summary([local.get(s,{}).get(field) if local.get(s,{}).get("valid") else None
                        for s in contract.campaign_seeds(cfg,phase)],cfg,median=True,salt=i+t)
                        for field in ("gain","drift","measured_motion","signed_asymmetry","fitted_pullback")}))
    forecast_summary = []
    for b in budgets:
        for strategy in ("rsb", "fisher"):
            local = {r["seed"]:r for r in predictions if (r["command_budget"],r["strategy"],r["controller_mode"]) == (b,strategy,"on")}
            forecast_summary.append(dict(command_budget=b,strategy=strategy,
                acquired=binary_summary([local.get(seed,{}).get("observed_event") for seed in seeds],cfg),
                predicted_acquisition_count=sum(r["predicted"]["event"] is True for r in local.values()),
                acquisition_time_error=sample_summary([local.get(seed,{}).get("error_blocks") for seed in seeds],cfg)))
    time_ratios=[]
    by_prediction={(r["command_budget"],r["seed"],r["strategy"]):r for r in predictions if r["controller_mode"] == "on"}
    for b in budgets:
        for seed in seeds:
            r,f=[endpoints.get((b,seed,s,"on"),{}) for s in ("rsb","fisher")]
            lo=hi=predicted=None
            if r.get("acquisition_time_exact") and f.get("acquisition_time_exact"):
                if r["acquisition_event"] and f["acquisition_event"]:
                    lo=hi=f["acquisition_blocks"]/r["acquisition_blocks"]
                elif r["acquisition_event"]:
                    lo=cfg["blocks_per_phase"]/r["acquisition_blocks"]
                elif f["acquisition_event"]:
                    hi=f["acquisition_blocks"]/cfg["blocks_per_phase"]
            forecasts=[by_prediction.get((b,seed,s),{}).get("predicted",{}) for s in ("rsb","fisher")]
            if all(x.get("event") is True for x in forecasts):
                predicted=forecasts[1]["time_blocks"]/forecasts[0]["time_blocks"]
            time_ratios.append(dict(command_budget=b,seed=seed,lower=lo,upper=hi,predicted=predicted,
                status="exact" if lo is not None and hi == lo else "censored" if lo is not None or hi is not None else "unresolved"))
    ratio_summaries=[]
    for b in budgets:
        local=[r for r in time_ratios if r["command_budget"] == b]
        ratio_summaries.append(dict(command_budget=b,
            exact_ratio=sample_summary([r["lower"] if r["status"] == "exact" else None for r in local],cfg,median=True),
            predicted_ratio=sample_summary([r["predicted"] for r in local],cfg,median=True),
            censored=sum(r["status"] == "censored" for r in local),unresolved=sum(r["status"] == "unresolved" for r in local),
            scope="Fisher/RSB acquisition time; observed-subset ratio is not an all-pair estimate when censored; no infinity imputation"))
    result = dict(base_result,
        selection=frozen["selection"], command_budgets=frozen["command_budgets"], primary=primary,
        contrasts=contrasts, success_rates=rates, secondary_kl_auc=secondary_kl,
        multiplicity="one primary joint test; component and secondary-budget comparisons are descriptive, not additional confirmatory claims",
        predictions=predictions, forecast_summary=forecast_summary,
        acquisition_time_ratios=time_ratios, acquisition_ratio_summaries=ratio_summaries,
        command_diagnostics=diagnostics, diagnostic_intervals=diagnostic_intervals, physics=physics, reach=reach,
        heldout_passive=passive, response_curves=response_curves, requirement_predictions=navigation,
        passive_comparison=passive_comparison(passive,rows(p/"divergence_floors.csv"),cfg),
        secondary_off_reference="same archived primary off trajectory; no duplicate training or independent evidence",
        replay_float_tolerance=dict(relative=1e-12, absolute=1e-14,
                                    threshold_decisions_exact=True, frozen_hashes_exact=True),
        planning=cfg["joint_power_plan"], artifact_contract=summary["artifact_contract"],
        scope="finite-horizon sampled tracking of the fitted exponent law with primary-task retention; not full-spectrum or continuous-time maintenance",
        failure_scope="finite observed departures are outcomes; numerical or measurement missingness remains unknown with adverse assignment; turnover alone does not establish regime loss")
    if contract.offline_review(cfg):
        result["selection_rationale"] = selection_rationale(frozen["selection"], cfg)
    else:
        result["highest_supported_claim"] = "acquisition_hold_task_advantage" if expected and primary["supported"] else "unresolved"
    sources = [Path(__file__), Path(__file__).with_name("plot_rnn_response.py"),
               Path(__file__).with_name("seed_statistics.py"),
               Path(contract.__file__), Path(__file__).parents[1]/"core/rnn_reach.py",
               Path(__file__).parents[1]/"core/rnn_command.py"]
    result["analysis_source_hashes"] = {str(f.relative_to(Path(__file__).parents[2])): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    return result


def command_target_from_base(base,cfg):
    from rstlib.core.rnn_response import command_target
    return command_target(base["beta_hat"],cfg)


def registered_criterion_report(criterion):
    label = "Registered criterion (27 Sept)"
    if criterion["basis"] != "registered_full_sample_size":
        label += " [configured-size analogue, not the full 24-pair test]"
    return ["", f"{label}: **{criterion['status'].replace('_', ' ')}**.",
            f"Resolved pairs: {criterion['n_resolved']}/{criterion['n_planned']} (required {criterion['required_resolved']}); "
            f"worst-case exact two-sided p={criterion['worst_case_two_sided_p']:.6g} "
            f"(must be < {criterion['alpha']:.6g}); RSB favoured under every missing-outcome assignment: "
            f"{'yes' if criterion['rsb_favored_under_every_assignment'] else 'no'}.",
            criterion["scope"]]


def selection_report(result):
    rationale = result["selection_rationale"]
    common, rsb = rationale["common_requirements"], rationale["rsb_requirements"]
    lines = ["", "## Operating-Point Selection", "", rationale["timing"],
             rationale["fisher_rule"], rationale["rsb_rule"], "",
             f"Common requirements: resolved fit-bank measurements, 0 < beta < 1, task score >= {common['task_min_score']:g}, and fit-seed fraction >= {common['fit_seed_fraction']:g}.",
             f"RSB design requirements: curvature <= {rsb['fisher_information_cap']:g}, directional-gain lower bound >= {rsb['directional_gain_lcb_floor']:g}, beta <= {rsb['beta_upper']:g}; confidence level {rsb['confidence']:g}.",
             rationale["scope"], "",
             "| Control | beta | Curvature | Gain lower bound | Task score | Common exclusions | RSB exclusions | Selected by |",
             "|---:|---:|---:|---:|---:|---|---|---|"]
    def number(value):
        return f"{value:.4g}" if contract.finite(value) else "unavailable"
    for row in result["selection"]["candidates"]:
        chosen = ", ".join(s for s, i in rationale["selected_indices"].items() if i == row["control_index"]) or "none"
        values = [number(row.get(k)) for k in ("control_value", "beta", "fisher_information", "steerability_lcb", "task_score_selection")]
        lines.append("| " + " | ".join([*values, row.get("common_exclusion_reasons") or "none",
                     row.get("rsb_exclusion_reasons") or "none", chosen]) + " |")
    missing = [s for s, i in rationale["selected_indices"].items() if i is None]
    if missing:
        lines += ["", "No operating point nominated for: " + ", ".join(missing) +
                  ". The corresponding command comparison was not observed; this is not a scientific rejection of that prescription."]
    return lines


def plot(run_dir, output_dir, dpi=None):
    from rstlib.analysis.plot_rnn_response import rows, failure_report, save_figure, optimizer_rate_report, training_safeguard_report
    result = analyze(run_dir)
    cfg = json.loads((Path(run_dir)/"resolved_config.json").read_text())
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/"analysis_summary.json",result)
    report = out/"rnn_report.md"
    review = contract.offline_review(cfg)
    headline = (f"Execution: {result['simulation_status']}. Scientific interpretation: **pending joint offline review**."
                if review else f"Headline: **{result['highest_supported_claim']}**. Execution: {result['simulation_status']}.")
    lines = ["# Experiment 2: Acquisition and Sustained Holding", "", headline, "",
             result["population_audit"]["scope"]]
    if review:
        lines += ["", result["interpretation_scope"],
                  "Counts below use the declared operational endpoint definitions. Their thresholds are reported settings, not an automatic decision about the theory. Statistical evidence is not withheld when completeness is low; observed-subset estimates and missing-outcome sensitivity must be read together."]
    lines += optimizer_rate_report(result["optimizer_rate_diagnostics"])
    lines += training_safeguard_report(result["training_safeguard_diagnostics"])
    paths = [report,out/"analysis_summary.json"]
    if result["simulation_status"] == "fit_incomplete":
        if review:
            lines += ["", "Registered criterion (27 Sept): not evaluated; fit bank incomplete, no validation comparison."]
        report.write_text("\n".join(lines+failure_report(result["numerical_failures"]))+"\n")
        return paths
    if review:
        lines += selection_report(result)
        lines += registered_criterion_report(result["primary"]["registered_criterion"])
    lines += ["",result["scope"]+".",result["failure_scope"]+".","",
              f"Acquisition deadline: {cfg['blocks_per_phase']} blocks. Hold: every one of the next {cfg['command_hold_blocks']} observations, without a return phase.",
              "The joint operational endpoint records nominal task feasibility, acquisition, every hold observation inside the KL tolerance, and short-task retention at every hold observation. The long task is secondary.","",
              "| Budget | Strategy | Joint successes / planned | Unknown | Probability interval |",
              "|---|---|---:|---:|---|"]
    for b in result["success_rates"]:
        for s in ("rsb","fisher"):
            r=result["success_rates"][b][s+"_on"]["joint_success"]
            lines.append(f"| {b} | {s} | {r['successes']}/{r['planned']} | {r['unknown']} | {r['confidence_interval']} |")
        c=result["contrasts"][b]["joint_success"]
        completeness = (f"unknown {c['n_unknown']}" if review else f"required {c['required_resolved']}")
        lines += ["",f"{b}: resolved {c['n_resolved']}/{c['n_planned']} ({completeness}); "
                  f"exact paired p={c['event_exact_two_sided_p']}; worst missing-assignment p={c['missing_outcome_sensitivity']['worst_case_two_sided_p']}."]
    lines += ["", "## Forecast and Budget", "", f"Secondary budget: {result['command_budgets']['status']}.",
              "The smallest qualifying multiplier is frozen from median fit-bank response kernels before validation. No qualifying forecast means no secondary launch, not an unreported failed comparison.",
              "Prediction errors and right-censored acquisitions remain in analysis_summary.json. A failed prediction is not an invalid trial.",
              "Both budgets share the same off trajectory; it is neither retrained nor counted as independent evidence.",
              "", "## Secondary Outcomes", "", "KL-AUC and its paired difference-in-differences remain visible: they reward partial progress and drift correction, unlike acquisition-and-hold success."]
    for item in result["forecast_summary"]:
        if item["command_budget"] == "secondary":
            lines.append(f"- Secondary {item['strategy']}: predicted acquisitions {item['predicted_acquisition_count']}/{cfg['evaluation_seeds']}; observed {item['acquired']}; timing error {item['acquisition_time_error']}.")
    for item in result["acquisition_ratio_summaries"]:
        lines.append(f"- {item['command_budget']} Fisher/RSB acquisition-time ratio: {item}.")
    for b,d in result["secondary_kl_auc"].items():
        lines.append(f"- {b}: KL-AUC DiD {d['difference_in_differences']}.")
    for r in result["reach"]["cells"]:
        if r["in_test_family"]:
            lines.append(f"- Reach tau={r['tau']:g}: paired mean difference {r['estimate']}, interval {r['confidence_interval']}; adverse-assignment Holm p={r['worst_case_holm_sign_p']}.")
    lines += ["", "All intervals resample independent seeds or use exact binary probability bounds. Missing outcomes remain in planned denominators. Family distance and tail mass are descriptive; fitted curvature is not asserted to equal empirical Fisher information.",
              result["multiplicity"]+".", "Between-observation excursions are unobserved."]
    report.write_text("\n".join(lines+failure_report(result["numerical_failures"]))+"\n")
    write_csv(out/"heldout_passive_predictions.csv",result["heldout_passive"])
    fig,axes=plt.subplots(2,3,figsize=(10.5,6.2),constrained_layout=True)
    for ax,field,label in zip(axes.flat,("beta_hat","tau_q95","empirical_tilt_information","gain","fitted_fisher_information","variance_ratio"),
          (r"$\widehat{\beta}_T$",r"$\tau_{0.95}$",r"$\widehat{\mathrm{Var}}(\log\tau)$",r"Median $\widehat{g}_z$",r"$\mathcal{I}_c(\widehat{\beta}_T)$",r"$\widehat{V}/\mathcal{I}_c$")):
        for r in result["physics"]:
            v=r[field]
            if v["estimate"] is not None:
                ax.plot(r["control_value"],v["estimate"],"o",color="#246b73")
                if v["interval"]: ax.vlines(r["control_value"],*v["interval"],color="#246b73")
        ax.set(xscale="log",xlabel=r"$\eta_G$",ylabel=label)
        ax.grid(alpha=.15)
    # Save high-resolution PNGs in the run; plot.py copies them to the manuscript.
    paths += save_figure(fig, out/"exp2_rnn_responses.png", max(400, dpi or 400)); plt.close(fig)
    timeline=rows(Path(run_dir)/"timeline.csv")
    fig,axes=plt.subplots(2,len(result["success_rates"]),figsize=(5.4*len(result["success_rates"]),6.5),squeeze=False,constrained_layout=True)
    for j,b in enumerate(result["success_rates"]):
        for strategy,color in (("rsb","#287d78"),("fisher","#b84b4e")):
            for mode,style in (("on","-"),("off",":")):
                for field,ax in (("symmetric_kl",axes[0,j]),("short_score",axes[1,j])):
                    med=[];lo=[];hi=[]
                    for block in range(1,cfg["blocks_per_phase"]+cfg["command_hold_blocks"]+1):
                        ref="primary" if mode == "off" else b
                        by={r["seed"]:r.get(field) for r in timeline if (r["command_budget"],r["strategy"],r["controller_mode"],r["block"])==(ref,strategy,mode,block)}
                        s=sample_summary([by.get(seed) for seed in contract.campaign_seeds(cfg,"validation")],cfg,median=True,salt=block)
                        med.append(s["estimate"] if s["estimate"] is not None else np.nan)
                        a=s["interval"] or [np.nan,np.nan];lo.append(a[0]);hi.append(a[1])
                    x=np.arange(1,len(med)+1)
                    ax.plot(x,med,style,color=color,label=f"{strategy.upper()} {mode}")
                    ax.fill_between(x,lo,hi,color=color,alpha=.09)
        axes[0,j].set(title=b.capitalize(),ylabel=r"$D_{\rm sym}$")
        axes[0,j].set_yscale("symlog",linthresh=.001)
        axes[0,j].axhline(cfg["epsilon_kl"],color="black",ls="--",lw=.8)
        axes[1,j].set(xlabel="Command block",ylabel="Short-task score")
        axes[1,j].axhline(cfg["task_min_score"],color="black",ls="--",lw=.8)
        for ax in axes[:,j]: ax.axvline(cfg["blocks_per_phase"]+.5,color="gray",ls="--",lw=.8)
    axes[0,0].legend(fontsize=8)
    paths += save_figure(fig, out/"exp2_rnn_adaptive_commands.png", max(400, dpi or 400)); plt.close(fig)
    return paths
