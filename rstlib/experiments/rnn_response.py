"""One bounded adaptive-RNN campaign: responses, predictions, fresh commands."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np

from rstlib.core.io_utils import save_arrays, write_csv, write_json
from rstlib.core.measurement import empirical_ks_distance
from rstlib.core.rnn_command import (
    ALL_NEURONS, FINITE_POSITIVE_RATES, law_samples, population_contract,
    population_tau, optimizer_rate_contract, optimizer_rates_valid,
)
from rstlib.core.rnn_reach import (
    KERNEL_PROBE_CONTRACT, KERNEL_EVALUATION_CONTRACT, ACQUISITION_PRIMARY_CONTRACT, kernel_horizon,
    kernel_reference_variances, kernel_targets, kernel_input_stream,
)
from rstlib.core.rnn_response import (
    CONTRACT, FAILURE_CONTRACT, action, command_target, horizon_bounds,
    predict_outward, probability_interval, requirement_outcome, response_records,
)
from rstlib.core.strategy_comparison import select_strategies, truncated_pareto_symmetric_kl
from rstlib.core import rnn_holding as holding
from rstlib.experiments import rnn_command as shared

SHAM_DIRECTION = "sham"


def source_hashes():
    root = Path(__file__).resolve().parents[2]
    sources = [Path(__file__), root/"rstlib/core/rnn_holding.py", root/"rstlib/core/rnn_response.py", root/"rstlib/core/rnn_reach.py", root/"rstlib/profiles.py",
               root/"rstlib/experiments/rnn_command.py", root/"rstlib/experiments/emergent.py",
               root/"rstlib/experiments/decoupling_rnn.py", root/"rstlib/core/rnn_command.py",
               root/"rstlib/core/measurement.py", root/"rstlib/core/forced_spectrum.py",
               root/"rstlib/core/strategy_comparison.py", root/"rstlib/core/mechanism_pilot.py"]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def resolved_config(config):
    if config["rnn_arm"].get("dataset", "synthetic") != "synthetic":
        raise ValueError("adaptive electricity replication awaits controlled-workflow review; no automatic launch")
    cfg = shared.resolved_config(config)
    if population_contract(cfg) != ALL_NEURONS:
        raise ValueError("new Exp1 campaigns require all neurons; legacy subset runs are analysis-only")
    if optimizer_rate_contract(cfg) != FINITE_POSITIVE_RATES:
        raise ValueError("new Exp1 campaigns require finite positive rates with diagnostic-only spread")
    if cfg["dataset"] != "synthetic":
        raise ValueError("adaptive electricity replication awaits controlled-workflow review; no automatic launch")
    if cfg.get("preparation_only") or cfg.get("candidate_bank_only"):
        raise ValueError("response campaign does not accept legacy bank/preparation roles")
    for key in ("response_times", "reach_lags"):
        if isinstance(cfg[key], str):
            cfg[key] = [int(x) for x in cfg[key].split(",")]
        values = cfg[key]
        if not values or any(not isinstance(x, (int, float)) or not np.isfinite(x)
                             or int(x) != x or x <= 0 for x in values):
            raise ValueError(f"{key} must contain positive integer values")
        if any(a >= b for a, b in zip(values, values[1:])):
            raise ValueError(f"{key} must be strictly increasing")
        cfg[key] = list(map(int, values))
    for key in ("command_block_steps", "reach_train_samples", "reach_test_samples", "response_evaluation_seeds"):
        if int(cfg[key]) != cfg[key] or cfg[key] < 1:
            raise ValueError(f"invalid {key}")
    if (len(cfg["response_times"]) < 4 or len(cfg["reach_lags"]) < 2
            or min(np.diff([0, *cfg["response_times"]])) < cfg["measurement_steps"]
            or cfg["command_block_steps"] < cfg["measurement_steps"]
            or cfg["response_times"][-1] < cfg["blocks_per_phase"]*cfg["command_block_steps"]
            or not 0 < cfg["validation_probe_scale"] <= 1
            or not 0 < cfg["reach_threshold"] < 1
            or cfg["response_evaluation_seeds"] < cfg["minimum_evaluation_seeds"]):
        raise ValueError("incomplete response, command or reach observation budget")
    for eta in cfg["control_values"]:
        if not cfg["eta_min"] < eta*math.exp(-cfg["probe_log_step"]) < eta*math.exp(cfg["probe_log_step"]) < cfg["eta_max"]:
            raise ValueError("declared response probes leave the actuator domain")
    names = []
    for requirement in cfg["response_requirements"]:
        names.append(requirement["name"])
        if not all(np.isfinite(requirement[k]) and requirement[k] > 0
                   for k in ("minimum_horizon", "minimum_stability", "minimum_task_score")):
            raise ValueError("invalid operational requirement")
    if len(names) != len(set(names)):
        raise ValueError("duplicate requirement names")
    # Kernel-memory probe (forward-only) and sham divergence-floor branch.
    if isinstance(cfg.get("kernel_taus"), str):
        cfg["kernel_taus"] = [float(x) for x in cfg["kernel_taus"].split(",")]
    taus = list(cfg.get("kernel_taus") or [])
    if (len(taus) < 2 or any(not np.isfinite(t) or t <= 0 for t in taus)
            or any(a >= b for a, b in zip(taus, taus[1:]))):
        raise ValueError("kernel_taus must be at least two strictly increasing positive time constants")
    cfg["kernel_taus"] = [float(t) for t in taus]
    reach_cells = cfg.get("reach_primary_taus", [])
    if isinstance(reach_cells, str):
        reach_cells = [float(t) for t in reach_cells.split(",") if t]
    if len(set(reach_cells)) != len(reach_cells) or any(t not in taus for t in reach_cells):
        raise ValueError("reach_primary_taus must be distinct registered kernel time constants")
    cfg["reach_primary_taus"] = list(reach_cells)
    for key in ("kernel_train_samples", "kernel_test_samples", "kernel_chunk_steps"):
        if int(cfg[key]) != cfg[key] or cfg[key] < 4:
            raise ValueError(f"invalid {key}")
    if int(cfg["kernel_test_replicates"]) != cfg["kernel_test_replicates"] or cfg["kernel_test_replicates"] < 2:
        raise ValueError("kernel_test_replicates must be at least two")
    cfg.setdefault("kernel_ridge", cfg["readout_ridge"])
    if (not np.isfinite(cfg["kernel_ridge"]) or cfg["kernel_ridge"] <= 0
            or not np.isfinite(cfg["kernel_warmup_times"]) or cfg["kernel_warmup_times"] <= 0
            or not 0 < cfg["kernel_threshold"] < 1
            or not np.isfinite(cfg["sham_kick_log_step"]) or not 0 < cfg["sham_kick_log_step"] < cfg["probe_log_step"]):
        raise ValueError("invalid kernel warm-up, threshold or sham kick")
    burn = math.ceil(cfg["task_design"]["burnin_input_steps"] + cfg["kernel_warmup_times"] * max(taus))
    cfg.setdefault("kernel_history_steps", burn)
    if int(cfg["kernel_history_steps"]) != cfg["kernel_history_steps"] or cfg["kernel_history_steps"] < burn:
        raise ValueError("kernel_history_steps must cover the declared warm-up")
    if isinstance(cfg.get("sham_phases"), str):
        cfg["sham_phases"] = [x for x in cfg["sham_phases"].split(",") if x]
    if any(phase not in ("fit", "validation") for phase in cfg["sham_phases"]):
        raise ValueError("sham_phases must name fit and/or validation")
    cfg.update(workflow_contract=CONTRACT, numerical_failure_contract=FAILURE_CONTRACT, adaptive_readouts=True,
               command_primary_contract=ACQUISITION_PRIMARY_CONTRACT,
               kernel_probe_contract=KERNEL_PROBE_CONTRACT,
               kernel_evaluation_contract=KERNEL_EVALUATION_CONTRACT,
               evaluation_seeds=cfg["response_evaluation_seeds"],
               readout_contract="joint_adamw_variance_normalized_two_task_loss",
               placement_contract="seed_relative_frozen_numeric_target",
               measurement_validity_contract="numerical_fitted_section_with_reported_family_adequacy",
               controller_contract="common_log_error_P_negative_route_sign",
               confirmatory=False, run_role="rnn_arm")
    if not holding.enabled(cfg):
        raise ValueError("new response campaigns require the acquisition-and-hold workflow")
    holding.offline_review(cfg)
    for key in ("command_hold_blocks", "network_seed_stride", "prediction_margin_blocks"):
        if int(cfg[key]) != cfg[key] or cfg[key] < 1:
            raise ValueError(f"invalid {key}")
    if cfg["prediction_margin_blocks"] >= cfg["blocks_per_phase"]:
        raise ValueError("forecast margin must precede deadline")
    multipliers = cfg["secondary_budget_multipliers"]
    if isinstance(multipliers, str):
        multipliers = [float(x) for x in multipliers.split(",")]
    if (not multipliers or any(not np.isfinite(x) or x <= 1 for x in multipliers)
            or any(a >= b for a,b in zip(multipliers, multipliers[1:]))):
        raise ValueError("secondary budget multipliers must increase above one")
    cfg["secondary_budget_multipliers"] = multipliers
    if cfg["response_aggregation"] != "median":
        raise ValueError("holding forecasts require the declared median response")
    cfg["command_primary_contract"] = holding.HOLD_CONTRACT
    cfg["command_schedule"] = "fixed_deadline_then_fixed_hold_no_return"
    cfg["actuator_relaxation_updates"] = cfg["drift_width_act"]/(cfg["kappa_act"]*cfg["actuator_dt"])
    cfg["rate_per_actuator_time_realized"] = cfg["max_log_step"]*cfg["actuator_relaxation_updates"]/cfg["command_block_steps"]
    span = cfg["train_steps"]+cfg["frozen_settle_steps"]+2*cfg["measurement_steps"]+max(
        max(cfg["response_times"]), (cfg["blocks_per_phase"]+cfg["command_hold_blocks"])*cfg["command_block_steps"])
    seeds = sorted(holding.campaign_seeds(cfg, "fit")+holding.campaign_seeds(cfg, "validation"))
    if any(b-a <= span for a,b in zip(seeds,seeds[1:])):
        raise ValueError("network/minibatch seed intervals overlap across seeds or phases")
    cfg["seed_stream_contract"] = "disjoint_per_network_training_intervals_paired_across_controls_and_branches"
    n, fit, evaluation = len(cfg["control_values"]), cfg["selection_seeds"], cfg["evaluation_seeds"]
    baseline = cfg["train_steps"] + cfg["frozen_settle_steps"] + 2*cfg["measurement_steps"]
    fit_branches = 3 + ("fit" in cfg["sham_phases"])
    validation_branches = 3 + ("validation" in cfg["sham_phases"])
    counts = dict(response_training=n*fit*(baseline + fit_branches*max(cfg["response_times"])),
                  fresh_origins=n*evaluation*baseline,
                  heldout_passive=2*evaluation*validation_branches*max(cfg["response_times"]),
                  commands=6*evaluation*(cfg["blocks_per_phase"]+cfg["command_hold_blocks"])*cfg["command_block_steps"])
    cfg["joint_power_plan"] = [holding.paired_joint_power(evaluation,
        evaluation-math.ceil(evaluation*cfg["minimum_evaluation_reliability_fraction"]), r, f)
        for r, f in ((.8,.2), (.7,.3), (.9,.1))]
    cfg["budget"] = dict(by_stage=counts, maximum_optimizer_updates=sum(counts.values()),
                         forward_only_readout_and_scoring_batches_not_in_update_count=True,
                         no_automatic_retries_or_ladder_extension=True)
    return cfg


def observe(state, cfg, budget, path):
    row, arrays = shared.measure(state, cfg, budget, path)
    row["stationarity_screen_passed"] = int(row["within_window_ks"] <= cfg["stationarity_ks_tolerance"])
    # Time variation is the measured response, not a reason to discard it.
    # A resolved projection does not imply the empirical law belongs to the
    # family. Only this fitted-section workflow uses the numerical flag alone.
    row["valid"] = int(row["numerical_resolved"] and row["optimizer_state_complete"]
                       and row["population_size"] >= cfg["minimum_active_units"]
                       and optimizer_rates_valid(row, cfg)
                       and row["boundary_hit_fraction"] <= cfg["max_boundary_hit_fraction"])
    tau = population_tau(arrays, cfg)
    row["tau_q95"] = float(np.quantile(tau, 0.95)) if tau.size else float("nan")
    return row, arrays


def origin(cfg, device, eta, seed, budget, prefix):
    state = shared.new_state(cfg, device, eta, seed)
    state.update(failure_prefix=prefix, training_context={"stage": "origin", "artifact_prefix": str(prefix)})
    shared.train(state, cfg["train_steps"] + cfg["frozen_settle_steps"], cfg, budget)
    first, fa = observe(state, cfg, budget, prefix.with_name(prefix.name+"_early.npz"))
    row, la = observe(state, cfg, budget, prefix.with_name(prefix.name+"_late.npz"))
    row.update(between_window_ks=empirical_ks_distance(
        law_samples(population_tau(fa, cfg), cfg),
        law_samples(population_tau(la, cfg), cfg)),
        beta_drift_per_update=(row["beta_hat"]-first["beta_hat"])/cfg["measurement_steps"])
    state["cohort"] = state["previous"].copy()
    scores, raw = shared.score(state, cfg, seed+40000000)
    save_arrays(prefix.with_name(prefix.name+"_tasks.npz"), targets=raw[0], predictions=raw[1])
    row.update(task_score=float(scores[0]), reach_task_score=float(scores[1]), seed=seed)
    return state, row


def response_paths(initial, base, index, cfg, budget, out, phase, *, progress=None):
    """Paired no-kick, -, + branches plus an optional sham branch.

    The sham branch receives an infinitesimal kick and otherwise identical
    training randomness; its fitted-law distance from the no-kick branch is the
    divergence floor of paired trajectories, reported separately from the
    signed response and never used in the gain.
    """
    rows, sham_rows = ([], []) if progress is None else progress
    amplitude = cfg["probe_log_step"] * (cfg["validation_probe_scale"] if phase == "validation" else 1)
    directions = [0, -1, 1] + ([SHAM_DIRECTION] if phase in cfg["sham_phases"] else [])
    for direction in directions:
        state = shared.clone_state(initial, cfg)
        state.update(failure_prefix=out/f"{phase}_c{index}_s{state['seed']}_d{direction}",
                     training_context=dict(stage="response", phase=phase, control_index=index, direction=direction))
        kick = cfg["sham_kick_log_step"] if direction == SHAM_DIRECTION else direction*amplitude
        state["actuator"].eta_g *= math.exp(kick)
        elapsed = 0
        for duration in cfg["response_times"]:
            state["training_context"]["observation_updates"] = duration
            shared.train(state, duration-elapsed-cfg["measurement_steps"], cfg, budget)
            path = out / f"{phase}_c{index}_s{state['seed']}_d{direction}_t{duration}.npz"
            row, _ = observe(state, cfg, budget, path)
            record = dict(control_index=index, seed=state["seed"], phase=phase,
                          direction=direction, amplitude=kick if direction == SHAM_DIRECTION else amplitude,
                          elapsed_updates=duration, origin_beta=base["beta_hat"], **row)
            (sham_rows if direction == SHAM_DIRECTION else rows).append(record)
            elapsed = duration
    return rows, sham_rows


def divergence_floors(response_rows, sham_rows, cfg):
    """Fitted-law KL between sham and no-kick branches at matched times."""
    centers = {(r["control_index"], r["seed"], r["elapsed_updates"]): r
               for r in response_rows if r["direction"] in (0, 0.0, "0")}
    result = []
    for r in sham_rows:
        key = (r["control_index"], r["seed"], r["elapsed_updates"])
        center = centers.get(key)
        valid = bool(center is not None and center["valid"] and r["valid"])
        floor = (truncated_pareto_symmetric_kl(r["beta_hat"], center["beta_hat"], cfg["tau_min"], cfg["tau_max"])
                 if valid else None)
        result.append(dict(control_index=key[0], seed=key[1], elapsed_updates=key[2], valid=valid,
                           sham_kick=r["amplitude"], divergence_floor=floor,
                           scope="paired-trajectory divergence under an infinitesimal kick; subtract or compare, never a gain"))
    return result


def _kernel_features(state, history, inputs, warmup, chunk_steps):
    """Carry recurrent state between read-only chunks; discard warm-up states."""
    torch = shared._torch()
    h = None
    with torch.no_grad():
        for values, keep in ((history[-warmup:], False), (inputs, True)):
            for start in range(0, len(values), chunk_steps):
                x = torch.from_numpy(values[start:start+chunk_steps]).to(state["device"])[None]
                states, h = state["model"].hidden_states(x, initial_state=h, return_state=True)
                if keep:
                    features = states[0].cpu().numpy().astype(float)
                    yield np.c_[features, np.ones(len(features))]


def kernel_scan(state, cfg, prefix, *, warmup_times=None, train_samples=None,
                test_samples=None, ridge=None, tag="kernel", return_details=False):
    """Fixed training N, independent replicated evaluation, matched scored inputs.

    All settings share a full reference history and scored stream coordinates.
    Shorter warm-up changes only how much history the network observes; targets
    always use the full reference history. Test streams never fit the readout.
    """
    taus = cfg["kernel_taus"]
    warmup = cfg["kernel_warmup_times"] if warmup_times is None else float(warmup_times)
    n_train = cfg["kernel_train_samples"] if train_samples is None else int(train_samples)
    n_test = cfg["kernel_test_samples"] if test_samples is None else int(test_samples)
    penalty_scale = cfg.get("kernel_ridge", cfg["readout_ridge"]) if ridge is None else float(ridge)
    burn = int(math.ceil(cfg["task_design"]["burnin_input_steps"] + warmup*max(taus)))
    history_steps = cfg["kernel_history_steps"]
    if burn > history_steps:
        raise ValueError("probe warm-up exceeds the common reference history")
    variances = np.asarray(kernel_reference_variances(taus))
    history_hashes, train_inputs, train_targets = [], None, None
    predictions, targets, test_inputs = [], [], []
    for stream in range(1 + cfg["kernel_test_replicates"]):
        count = n_test if stream else n_train
        history, inputs = kernel_input_stream(state["seed"], stream, cfg["input_dim"], history_steps, count)
        history_hashes.append(hashlib.sha256(history.tobytes()).hexdigest())
        u = np.tanh(np.concatenate([history[:, 0], inputs[:, 0]]).astype(float))
        y = kernel_targets(u, taus)[history_steps:]
        features = _kernel_features(state, history, inputs, burn, cfg["kernel_chunk_steps"])
        if stream == 0:
            x = np.concatenate(list(features))
            penalty = np.eye(x.shape[1]) * penalty_scale * len(x)
            penalty[-1, -1] = 0
            weights = np.linalg.solve(x.T@x + penalty, x.T@y)
            train_inputs, train_targets = inputs, y
            del x, penalty
        else:
            predictions.append(np.concatenate([chunk @ weights for chunk in features]))
            targets.append(y)
            test_inputs.append(inputs)
    targets, predictions = np.asarray(targets), np.asarray(predictions)
    replicate_scores = 1 - ((predictions-targets)**2).mean(axis=1)/variances
    zero_scores = 1 - (targets**2).mean(axis=1)/variances
    training_mean = train_targets.mean(axis=0)
    mean_scores = 1 - ((targets-training_mean)**2).mean(axis=1)/variances
    scores = replicate_scores.mean(axis=0)
    details = dict(scores=replicate_scores, zero_scores=zero_scores, training_mean_scores=mean_scores)
    save_arrays(prefix.with_name(f"{prefix.name}_{tag}.npz"), targets=targets, predictions=predictions,
                train_inputs=train_inputs, train_targets=train_targets, test_inputs=np.asarray(test_inputs),
                training_mean=training_mean, history_sha256=np.asarray(history_hashes),
                readout_weights=weights, taus=np.asarray(taus), reference_variances=variances,
                warmup_input_steps=burn, history_steps=history_steps, train_samples=n_train,
                test_samples=n_test, test_replicates=cfg["kernel_test_replicates"], ridge=penalty_scale,
                evaluation_contract=KERNEL_EVALUATION_CONTRACT, **details)
    result = (scores, kernel_horizon(taus, scores, cfg["kernel_threshold"]))
    return (*result, details) if return_details else result


def reach_scan(state, cfg, prefix):
    """Fixed-N delayed-transform readout probe, not a proven theoretical horizon.

    Independent train/test streams; all lags share exactly N feature rows and
    the same ridge penalty. This never changes the adapting learner's heads.
    """
    torch = shared._torch()
    burn = cfg["task_design"]["burnin_input_steps"] + max(cfg["reach_lags"])
    data = []
    with torch.no_grad():
        for offset, count in ((70000000, cfg["reach_train_samples"]), (71000000, cfg["reach_test_samples"])):
            x, _ = shared.batch(cfg, state["device"], state["seed"]+offset,
                                size=1, burnin=burn, scored=count)
            features = state["model"].hidden_states(x)[0, burn:].cpu().numpy().astype(float)
            u = np.tanh(x[0, :, 0].cpu().numpy()).astype(float)
            targets = np.stack([u[burn-lag:burn-lag+count] for lag in cfg["reach_lags"]], axis=1)
            data.append((np.c_[features, np.ones(count)], targets))
    (x, y), (test, targets) = data
    penalty = np.eye(x.shape[1]) * cfg["readout_ridge"] * len(x)
    penalty[-1, -1] = 0
    weights = np.linalg.solve(x.T@x + penalty, x.T@y)
    predictions = test@weights
    variance = cfg["task_design"]["reference_variances"][0] / math.tanh(1/(2*cfg["task_time_constant"]))
    scores = 1 - ((predictions-targets)**2).mean(axis=0)/variance
    save_arrays(prefix.with_name(prefix.name+"_reach.npz"), targets=targets, predictions=predictions,
                readout_weights=weights, lags=cfg["reach_lags"], reference_variance=variance)
    bounds = horizon_bounds(cfg["reach_lags"], scores, cfg["reach_threshold"])
    return scores, bounds


def freeze_predictions(bases, responses, cfg):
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
    selection = select_strategies(candidates, {**cfg, "allow_diagnostic_selection": False})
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
    result["command_budgets"] = holding.budget_schedule(result, cfg)
    return result


def commands(initial, base, strategy, model, cfg, budget, out, *, progress=None):
    """Execute the current acquisition-and-hold command schedule."""
    if not holding.enabled(cfg):
        raise ValueError("commands require the acquisition-and-hold workflow")
    return hold_commands(initial, base, strategy, model, cfg, budget, out, progress=progress)


def hold_trial(base, strategy, mode, rows, cfg, *, failure_id=None):
    endpoint = holding.joint_endpoint(rows, base, cfg)
    losses = [r["symmetric_kl"] for r in rows]
    complete = len(rows) == cfg["blocks_per_phase"]+cfg["command_hold_blocks"]
    held = [r for r in rows if r["block"] > cfg["blocks_per_phase"]]
    return dict(seed=base["seed"], strategy=strategy, controller_mode=mode,
                command_budget=cfg.get("command_budget", "primary"), trajectory=0,
                condition="equal_kl_acquire_and_hold", **endpoint,
                valid=int(complete and all(r["valid"] for r in rows)),
                execution_status="numerical_failure" if failure_id else "complete",
                failure_id=failure_id, observed_blocks=len(rows),
                nominal_task_score=base["task_score"], nominal_reach_task_score=base["reach_task_score"],
                command_tracking_kl_auc=float(np.mean(losses))
                    if complete and all(holding.finite(loss) for loss in losses) else None,
                hold_max_kl=max((r["symmetric_kl"] for r in held), default=None)
                    if len(held) == cfg["command_hold_blocks"] and all(holding.finite(r["symmetric_kl"]) for r in held) else None,
                control_energy=rows[-1]["control_energy"] if rows else None,
                secondary_long_hold_score=float(np.mean([r["long_score"] for r in held])) if held else None)


def hold_commands(initial, base, strategy, model, cfg, budget, out, *, progress=None):
    """One target throughout acquisition and holding; modes clone the origin."""
    target = command_target(base["beta_hat"], cfg)
    predictions = {mode: predict_outward(base["beta_hat"], target, initial["actuator"].eta_g,
                   model["times"], model["gains"], model["drifts"], cfg, mode == "on")
                   if model["usable"] and target else [] for mode in ("off", "on")}
    write_json(out/f"target_{strategy}_{initial['seed']}.json",
               dict(origin_beta=base["beta_hat"], target_beta=target, predictions=predictions,
                    command_budget=cfg["command_budget"], frozen_before_branches=True,
                    scope="seed-relative target; budget fixed using fit networks only; no outcome tuning"))
    progress = progress if progress is not None else dict(trials=[], timeline=[])
    for mode in holding.budget_modes(cfg["command_budget"]):
        state = shared.clone_state(initial, cfg)
        state.update(failure_prefix=out/f"seed{state['seed']}_{strategy}_{mode}",
                     training_context=dict(stage="command", strategy=strategy, controller_mode=mode,
                                           command_budget=cfg["command_budget"]))
        beta, z, spent = base["beta_hat"], math.log(initial["actuator"].eta_g), 0.0
        local, raw_tasks = [], []
        task_path = out/f"seed{state['seed']}_{strategy}_{mode}_tasks.npz"
        progress.update(task_arrays=raw_tasks, task_path=task_path)
        for block in range(1, cfg["blocks_per_phase"]+cfg["command_hold_blocks"]+1):
            state["training_context"]["block"] = block
            a = action(beta, target if target else float("nan"), z, spent, cfg, mode == "on")
            z, spent = z+a, spent+a*a
            state["actuator"].eta_g = math.exp(z)
            state["actuator"].reset_diagnostics()
            shared.train(state, cfg["command_block_steps"]-cfg["measurement_steps"], cfg, budget)
            hits, values = state["actuator"].n_hits, state["actuator"].n_values
            row, _ = observe(state, cfg, budget, out/f"seed{state['seed']}_{strategy}_{mode}_block{block}.npz")
            hits += state["actuator"].n_hits
            values += state["actuator"].n_values
            beta = row["beta_hat"]
            loss = (truncated_pareto_symmetric_kl(beta, target, cfg["tau_min"], cfg["tau_max"])
                    if holding.finite(beta) and beta > 0 and target else None)
            scores, raw = shared.score(state, cfg, state["seed"]+50000000+block*cfg["evaluation_batches"])
            raw_tasks.append(raw)
            row.update(seed=state["seed"], strategy=strategy, controller_mode=mode,
                       command_budget=cfg["command_budget"], block=block,
                       command_phase="acquire" if block <= cfg["blocks_per_phase"] else "hold",
                       target_beta=target, action=a, log_eta=z, control_energy=spent, symmetric_kl=loss,
                       short_score=float(scores[0]), long_score=float(scores[1]),
                       block_boundary_hit_fraction=hits/values if values else None)
            row["observation_status"] = holding.observation_state(row, target, cfg)
            local.append(row)
            progress["timeline"].append(row)
        raw = np.stack(raw_tasks)
        save_arrays(task_path, targets=raw[:,0], predictions=raw[:,1])
        trial = hold_trial(base, strategy, mode, local, cfg)
        trial["predicted_acquisition"] = holding.arrival_endpoint(predictions[mode], cfg)
        progress["trials"].append(trial)
    return progress["trials"], progress["timeline"]


def unavailable_origin(identity, failure_id):
    """Missing measurements are explicit nulls, never failed task scores."""
    row = dict(identity, valid=0, failure_id=failure_id, status="numerical_failure",
               horizon_status="unresolved", kernel_horizon_status="unresolved",
               kernel_horizon_nonmonotone=False)
    row.update({key: None for key in (
        "beta_hat", "task_score", "reach_task_score", "tau_q95", "fitted_fisher_information",
        "empirical_tilt_information", "variance_ratio", "family_ks", "tail_mass_given_active",
        "horizon_lower", "horizon_upper", "kernel_horizon_lower", "kernel_horizon_upper")})
    return row


def run(config, output_dir):
    cfg = resolved_config(config)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != "run_metadata.json" for p in out.iterdir()):
        raise ValueError("response campaign requires empty output; no overwrite/retry")
    torch = shared._torch()
    torch.set_num_threads(cfg["num_threads"])
    device, budget = shared._select_device(cfg["device"]), shared.Budget(cfg)
    write_json(out/"resolved_config.json", cfg)
    write_json(out/"planned_budget.json", cfg["budget"])
    hashes = source_hashes()
    write_json(out/"source_hashes.json", hashes)
    config_hash = hashlib.sha256((out/"resolved_config.json").read_bytes()).hexdigest()
    tables = {name: [] for name in ("fit_origins", "fit_responses", "validation_origins",
              "validation_responses", "sham_responses", "reach_curves", "kernel_curves",
              "trials", "timeline", "baselines")}
    networks = [dict(phase=phase, control_index=i, control_value=eta, replica=r,
                     seed=holding.campaign_seeds(cfg, phase)[r], status="not_started")
                for phase, count, offset in (("fit", cfg["selection_seeds"], 300000),
                                             ("validation", cfg["evaluation_seeds"], 1000000))
                for i, eta in enumerate(cfg["control_values"]) for r in range(count)]
    failures, frozen, frozen_hash = [], None, None

    def persist():
        if hashlib.sha256((out/"resolved_config.json").read_bytes()).hexdigest() != config_hash:
            raise ValueError("resolved configuration changed during campaign")
        if frozen_hash and hashlib.sha256((out/"frozen_predictions.json").read_bytes()).hexdigest() != frozen_hash:
            raise ValueError("frozen predictions changed during campaign")
        for name, data in tables.items():
            write_csv(out/f"{name}.csv", data)
        write_json(out/"numerical_failures.json", dict(contract=FAILURE_CONTRACT, failures=failures))
        # Commit status last, after the progressively saved scientific tables.
        write_json(out/"network_manifest.json", dict(contract=FAILURE_CONTRACT, networks=networks,
                   resolved_config_sha256=config_hash, frozen_predictions_sha256=frozen_hash,
                   completed_training_updates=budget.completed, attempted_training_updates=budget.attempted,
                   reserved_optimizer_updates=budget.used, device=str(device), torch_version=torch.__version__,
                   source_hashes=hashes))

    def finish(status):
        persist()
        archived = len(list((out/"commands").rglob("seed*_block*.npz")))
        floors = divergence_floors(tables["fit_responses"]+tables["validation_responses"], tables["sham_responses"], cfg)
        write_csv(out/"divergence_floors.csv", floors)
        summary = dict(status=status, workflow_contract=CONTRACT, numerical_failure_contract=FAILURE_CONTRACT,
            population_estimand=cfg["population_estimand"], law_estimator=cfg["law_estimator"],
            optimizer_rate_contract=cfg["optimizer_rate_contract"],
            confirmatory=False, kernel_probe_contract=KERNEL_PROBE_CONTRACT, n_sham_rows=len(tables["sham_responses"]),
            measurement_validity_contract=cfg["measurement_validity_contract"], device=str(device), torch_version=torch.__version__,
            optimizer_updates=budget.completed, attempted_training_updates=budget.attempted, reserved_optimizer_updates=budget.used,
            n_numerical_failures=len(failures), n_trials=len(tables["trials"]), n_timeline_rows=len(tables["timeline"]),
            n_planned_seed_pairs=cfg["evaluation_seeds"], resolved_config_sha256=config_hash,
            frozen_predictions_sha256=frozen_hash, source_hashes=hashes,
            artifact_contract=dict(n_archived_block_spectra=archived, n_expected_block_spectra=len(tables["timeline"]),
                                   archive_consistent=archived == len(tables["timeline"])),
            scope="development campaign; numerical failures remain unresolved in planned denominators; no replacement seeds")
        write_json(out/"summary.json", summary)
        return summary

    persist()
    print(f"adaptive response campaign device={device}; cap={budget.maximum} updates", flush=True)
    for network in networks:
        identity = {k: network[k] for k in ("phase", "control_index", "control_value", "replica", "seed")}
        phase, index, eta, seed = (identity[k] for k in ("phase", "control_index", "control_value", "seed"))
        if phase == "validation" and frozen is None:
            frozen = freeze_predictions(tables["fit_origins"], tables["fit_responses"], cfg)
            write_json(out/"frozen_predictions.json", frozen)
            frozen_hash = hashlib.sha256((out/"frozen_predictions.json").read_bytes()).hexdigest()
        selected = [s for s in ("fisher", "rsb") if frozen and frozen["selection"].get(s) is not None
                    and frozen["selection"][s]["control_index"] == index]
        command_configs = [("primary", {**cfg, "command_budget": "primary"})]
        secondary = frozen["command_budgets"]["secondary"] if frozen else None
        if secondary:
            command_configs.append(("secondary", {**holding.budget_config(cfg, secondary["multiplier"]),
                                                   "command_budget": "secondary"}))
        count = cfg["selection_seeds"] if phase == "fit" else cfg["evaluation_seeds"]
        print(f"{phase} control={eta} seed={identity['replica']+1}/{count} updates={budget.completed}", flush=True)
        network["status"] = "running"
        persist()
        prefix = out/"measurements"/f"{phase}_c{index}_s{seed}"
        base, state, failure_id = None, None, None
        response, sham, progress = [], [], dict(trials=[], timeline=[])
        try:
            state, base = origin(cfg, device, eta, seed, budget, prefix)
            base.update(identity)
            scores, horizon = reach_scan(state, cfg, prefix)
            kernel_scores, bounds = kernel_scan(state, cfg, prefix)
            base.update(horizon_status=horizon["status"], horizon_lower=horizon["lower"], horizon_upper=horizon["upper"],
                        kernel_horizon_status=bounds["status"], kernel_horizon_lower=bounds["lower"],
                        kernel_horizon_upper=bounds["upper"], kernel_horizon_nonmonotone=bounds["nonmonotone"])
            tables["reach_curves"].extend(dict(phase=phase, control_index=index, seed=seed, lag=lag,
                score=float(score), sample_budget=cfg["reach_train_samples"]) for lag, score in zip(cfg["reach_lags"], scores))
            tables["kernel_curves"].extend(dict(phase=phase, control_index=index, control_value=eta, seed=seed, tau=tau,
                score=float(score), sample_budget=cfg["kernel_train_samples"], warmup_input_steps=int(math.ceil(
                cfg["task_design"]["burnin_input_steps"]+cfg["kernel_warmup_times"]*max(cfg["kernel_taus"]))))
                for tau, score in zip(cfg["kernel_taus"], kernel_scores))
            if phase == "fit" or selected:
                response_paths(state, base, index, cfg, budget, out/"responses", phase, progress=(response, sham))
            for strategy in selected:
                for name, command_cfg in command_configs:
                    directory = out/"commands"/name if name else out/"commands"
                    commands(state, base, strategy, frozen["models"][str(index)], command_cfg, budget, directory, progress=progress)
            network["status"] = "complete"
        except shared.TrainingNumericsError as error:
            failure_id = f"numerical_{len(failures)+1:04d}"
            failures.append(dict(identity, failure_id=failure_id, details=error.details,
                                 frozen_predictions_sha256=frozen_hash))
            network.update(status="numerical_failure", failure_id=failure_id)
            print(f"[numerical failure] {phase} control={eta} seed={seed}: {error}; "
                  + ("stop before nomination" if phase == "fit" else "retain planned case; continue other networks"), flush=True)
            if base is None:
                base = unavailable_origin(identity, failure_id)
            if progress.get("task_arrays"):
                raw = np.stack(progress["task_arrays"])
                save_arrays(progress["task_path"], targets=raw[:, 0], predictions=raw[:, 1])
            # Pending observations carry nulls and a failure reference. They do
            # not create spectra, fake time-series rows or ordinary censoring.
            for name, field, grid, size in (("reach_curves", "lag", cfg["reach_lags"], cfg["reach_train_samples"]),
                                           ("kernel_curves", "tau", cfg["kernel_taus"], cfg["kernel_train_samples"])):
                if not any(r["phase"] == phase and r["control_index"] == index and r["seed"] == seed for r in tables[name]):
                    tables[name].extend(dict(identity, **{field: value}, score=None, sample_budget=size,
                                             failure_id=failure_id) for value in grid)
            if phase == "fit" or selected:
                directions = [0, -1, 1] + ([SHAM_DIRECTION] if phase in cfg["sham_phases"] else [])
                for d in directions:
                    records = sham if d == SHAM_DIRECTION else response
                    for t in cfg["response_times"]:
                        if not any(r["direction"] == d and r["elapsed_updates"] == t for r in records):
                            records.append(dict(identity, direction=d, elapsed_updates=t, valid=0, beta_hat=None,
                                origin_beta=base["beta_hat"], amplitude=None, failure_id=failure_id))
            for strategy in selected:
                for name, command_cfg in command_configs:
                    for mode in holding.budget_modes(name):
                        def matches(r):
                            return r["strategy"] == strategy and r["controller_mode"] == mode and r.get("command_budget") == name
                        if not any(matches(r) for r in progress["trials"]):
                            observed = [r for r in progress["timeline"] if matches(r)]
                            progress["trials"].append(hold_trial(base, strategy, mode, observed, command_cfg, failure_id=failure_id))
        tables[f"{phase}_origins"].append(base)
        tables[f"{phase}_responses"].extend(response)
        tables["sham_responses"].extend(sham)
        tables["trials"].extend(progress["trials"])
        tables["timeline"].extend(progress["timeline"])
        for strategy in selected:
            tables["baselines"].append(dict(base, strategy=strategy, nominal_task_score=base["task_score"],
                                            nominal_reach_task_score=base["reach_task_score"]))
        del state
        persist()
        if failure_id and phase == "fit":
            return finish("fit_incomplete")
    return finish("complete")


def inspect_origin_failure(source, control_index, replica):
    """Replay one unobserved validation origin, never resume or replace a trial."""
    import contextlib
    import csv
    from datetime import datetime, timezone
    import sys

    source = Path(source).resolve()
    cfg = json.loads((source/"resolved_config.json").read_text())
    metadata = json.loads((source/"run_metadata.json").read_text())
    if (metadata.get("status") != "failed" or cfg.get("workflow_contract") != CONTRACT
            or "nonfinite training loss" not in metadata.get("error", "")):
        raise ValueError("inspection requires a failed response campaign with a nonfinite training loss")
    if not (0 <= control_index < len(cfg["control_values"]) and 0 <= replica < cfg["evaluation_seeds"]):
        raise ValueError("control_index and replica must identify a planned validation origin (zero-based)")
    # Same seed rule as the campaign manifest (stride-aware; legacy stride is 1).
    seed = holding.campaign_seeds(cfg, "validation")[replica]
    with (source/"validation_origins.csv").open(newline="") as handle:
        completed = list(csv.DictReader(handle))
    if any(int(r["control_index"]) == control_index and int(r["seed"]) == seed for r in completed):
        raise ValueError("requested origin already completed; inspection will not replace it")
    name = f"validation_c{control_index}_s{seed}"
    if list((source/"measurements").glob(name+"*.npz")):
        raise ValueError("origin has measurements; this inspection only covers failure before measurement")
    out = source/"failure_inspection"/name
    out.mkdir(parents=True, exist_ok=False)

    class Tee:
        def __init__(self, console, log):
            self.console, self.log = console, log

        def write(self, message):
            self.console.write(message)
            self.log.write(message)
            self.log.flush()
            return len(message)

        def flush(self):
            self.console.flush()
            self.log.flush()

    with (out/"inspection.log").open("x", buffering=1) as log, contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
        updates = cfg["train_steps"] + cfg["frozen_settle_steps"]
        result = dict(status="running", purpose="failure_forensics_only_not_an_inferential_replica",
                      source=str(source), seed=seed, control_index=control_index, replica=replica,
                      control_value=cfg["control_values"][control_index], maximum_optimizer_updates=updates,
                      started_at=datetime.now(timezone.utc).isoformat(), source_hashes=source_hashes(),
                      original_failure=metadata["error"],
                      original_source_hashes_available=(source/"source_hashes.json").exists(),
                      archived_input_hashes={name: hashlib.sha256((source/name).read_bytes()).hexdigest()
                                             for name in ("resolved_config.json", "run_metadata.json", "frozen_predictions.json")},
                      policy="same archived settings and seed; halt on first nonfinite stage; no campaign continuation")
        write_json(out/"resolved_config.json", cfg)
        write_json(out/"inspection.json", result)
        state = None
        try:
            torch = shared._torch()
            torch.set_num_threads(cfg["num_threads"])
            device = shared._select_device(cfg["device"])
            result.update(device=str(device), torch_version=torch.__version__, cuda_version=torch.version.cuda)
            if str(device).startswith("cuda"):
                result.update(gpu=torch.cuda.get_device_name(device),
                              compute_capability=list(torch.cuda.get_device_capability(device)),
                              build_architectures=torch.cuda.get_arch_list())
            print(f"origin inspection device={device} seed={seed} eta_G={result['control_value']} "
                  f"maximum_updates={updates}; original campaign untouched", flush=True)
            write_json(out/"inspection.json", result)
            budget = shared.Budget({**cfg, "budget": {"maximum_optimizer_updates": updates}})
            state = shared.new_state(cfg, device, result["control_value"], seed)
            state.update(failure_prefix=out/"origin", training_progress_interval=100,
                         training_context=dict(stage="origin_inspection", control_index=control_index, replica=replica))
            shared.train(state, updates, cfg, budget)
            result["status"] = "not_reproduced_within_origin_budget"
        except shared.TrainingNumericsError as error:
            result.update(status="nonfinite_reproduced", training_failure=error.details)
            print(str(error), flush=True)
        except Exception as error:
            import traceback
            result.update(status="inspection_error", error=f"{type(error).__name__}: {error}")
            traceback.print_exc()
            raise
        finally:
            result.update(finished_at=datetime.now(timezone.utc).isoformat(),
                          completed_optimizer_updates=int(state["step"]) if state is not None else 0)
            write_json(out/"inspection.json", result)
            print(f"[inspection] status={result['status']} report={out/'inspection.json'}", flush=True)
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Bounded forensics for a failed Exp1 origin; never resumes a campaign.")
    parser.add_argument("--inspect-origin-failure", required=True, type=Path, metavar="RNN_RESULTS")
    parser.add_argument("--control-index", required=True, type=int, help="zero-based control index")
    parser.add_argument("--replica", required=True, type=int, help="zero-based validation replica")
    args = parser.parse_args()
    inspect_origin_failure(args.inspect_origin_failure, args.control_index, args.replica)
