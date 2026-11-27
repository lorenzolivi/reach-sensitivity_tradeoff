"""Shared learner, measurements and checkpoints for trained DiagGate RNNs.

No stationary law is injected or assumed to be realized. The declared recipe
may bound realized gates and emergency-clip gradients; beta is always measured.
"""

from __future__ import annotations

import copy
import gzip
import json
import math
from pathlib import Path

import numpy as np

from rstlib.core.io_utils import save_arrays, write_json
from rstlib.core.measurement import transport_time_constants
from rstlib.core.real_data import real_batch, validate_forecast_config
from rstlib.core.mechanism_pilot import TASK_CLAIM_CONTRACT, task_scores
from rstlib.core.rnn_command import (
    RNN_ARM_CONTRACT, ALL_NEURONS, conditional_tail, law_estimator,
    population_contract, population_mask, optimizer_rate_contract,
    BANK_CONTRACT, SUPPORT_CONTRACT, FISHER_CONTRACT, READOUT_CONTRACT,
    task_design, window_law, transport_numerical_support,
    validate_training_safeguards, gradient_diagnostics,
)
from rstlib.experiments.decoupling_rnn import _make_actuator, _cpu_tree
from rstlib.experiments.emergent import (
    _build_free_gate_rnn,
    _projected_adamw_neuron_rates,
    _select_device,
    _torch,
)


def resolved_config(config):
    cfg = copy.deepcopy(config["rnn_arm"])
    validate_training_safeguards(cfg)
    if cfg.get("adaptive_readouts", False):
        raise ValueError("adaptive readouts require the response-campaign dispatcher, not a legacy override")
    cfg["data_identity"] = validate_forecast_config(cfg)
    if cfg.get("dataset", "synthetic") == "electricity":
        if isinstance(cfg["forecast_horizons"], str):
            cfg["forecast_horizons"] = [int(x) for x in cfg["forecast_horizons"].split(",")]
        if (len(cfg["forecast_horizons"]) != 2
                or cfg["forecast_horizons"][0] >= cfg["forecast_horizons"][1]
                or int(cfg["forecast_context_hours"]) != cfg["forecast_context_hours"]
                or cfg["forecast_context_hours"] < 2):
            raise ValueError("electricity requires two increasing horizons and an integer context >= 2")
    if not isinstance(cfg.get("candidate_bank_only", False), bool):
        raise ValueError("candidate_bank_only must be boolean")
    if not isinstance(cfg.get("preparation_only", False), bool):
        raise ValueError("preparation_only must be boolean")
    if cfg.get("preparation_only", False) and cfg.get("candidate_bank_only", False):
        raise ValueError("bank and preparation are separate roles")
    if bool(cfg.get("preparation_bank")) != cfg.get("preparation_only", False):
        raise ValueError("preparation-only requires its completed candidate bank")
    if cfg.get("measurement_estimand", "full_active_population") not in {
        "full_active_population", "active_tail_interval", "all_neuron_tail_interval"
    }:
        raise ValueError("unknown population estimand")
    if (cfg.get("measurement_estimand") == "all_neuron_tail_interval"
            and population_contract(cfg) != ALL_NEURONS):
        raise ValueError("all-neuron tail requires the all-neuron population")
    if conditional_tail(cfg) and cfg["measurement_support"] != "declared":
        raise ValueError("conditional tail requires a fixed declared interval")
    if not isinstance(cfg.get("task_diagnostics", False), bool):
        raise ValueError("task_diagnostics must be boolean")
    if cfg["measurement_support"] == "transport_float64_envelope":
        if (
            cfg.get("measurement_tau_min") is not None
            or cfg.get("measurement_tau_max") is not None
        ):
            raise ValueError(
                "explicit measurement bounds require measurement_support=declared"
            )
        cfg["tau_min"], cfg["tau_max"] = transport_numerical_support()
    elif cfg["measurement_support"] == "declared":
        cfg["tau_min"], cfg["tau_max"] = (
            cfg["measurement_tau_min"],
            cfg["measurement_tau_max"],
        )
    else:
        raise ValueError("unknown measurement support declaration")
    bounds = (
        cfg["tau_min"],
        cfg["tau_max"],
        cfg["actuator_tau_min"],
        cfg["actuator_tau_max"],
    )
    if (
        not all(isinstance(v, (int, float)) and np.isfinite(v) for v in bounds)
        or not 0 < cfg["actuator_tau_min"] < cfg["actuator_tau_max"]
    ):
        raise ValueError("invalid separate actuator/measurement bounds")
    if (
        cfg.get("confirmatory", False)
        or cfg.get("calibration_source")
        or cfg.get("allow_diagnostic_selection", False)
    ):
        raise ValueError(
            "the bounded RNN arm is development-only and cannot reuse an old calibration"
        )
    for key in ("control_values", "settle_steps", "endpoint_log_offsets"):
        if isinstance(cfg[key], str):
            cfg[key] = [float(x) for x in cfg[key].split(",")]
        if (
            not np.isfinite(cfg[key]).all()
            or any(x <= 0 for x in cfg[key])
            or any(a >= b for a, b in zip(cfg[key], cfg[key][1:]))
        ):
            raise ValueError(
                f"rnn_arm.{key} must be finite, positive, strictly ordered"
            )
    integer_keys = (
        "hidden_size",
        "input_dim",
        "batch_size",
        "train_steps",
        "frozen_settle_steps",
        "readout_batches",
        "evaluation_batches",
        "scored_input_steps",
        "selection_seeds",
        "calibration_seeds",
        "evaluation_seeds",
        "measurement_steps",
        "measurement_snapshots",
        "probe_batch_size",
        "probe_scored_steps",
        "rayleigh_samples",
        "minimum_active_units",
        "blocks_per_phase",
        "bootstrap",
        "minimum_evaluation_seeds",
        "num_threads",
        "minimum_tail_units",
        "tail_bootstrap",
        "diagnostic_burnin_multiplier",
    )
    for key in integer_keys:
        if int(cfg[key]) != cfg[key] or cfg[key] < 1:
            raise ValueError(f"invalid positive integer rnn_arm.{key}")
    if len(cfg["settle_steps"]) != 2 or any(int(x) != x for x in cfg["settle_steps"]):
        raise ValueError("exactly two distinct integer settle durations are required")
    cfg["settle_steps"] = list(map(int, cfg["settle_steps"]))
    if (
        len(cfg["control_values"]) < 3
        or cfg["selection_seeds"] < 2
        or cfg["calibration_seeds"] < 2
        or cfg["measurement_snapshots"] < 4
        or cfg["measurement_steps"] % cfg["measurement_snapshots"]
    ):
        raise ValueError(
            "need three candidates, independent seeds, and complete equal measurement windows"
        )
    if (
        not 0 < cfg["tau_min"] < cfg["tau_max"]
        or not 0
        < cfg["eta_min"]
        < min(cfg["control_values"])
        < max(cfg["control_values"])
        < cfg["eta_max"]
    ):
        raise ValueError("invalid fixed support or control domain")
    for key in (
        "learning_rate",
        "readout_ridge",
        "task_time_constant",
        "reach_task_time_constant",
        "task_burnin_times",
        "kappa_act",
        "drift_width_act",
        "actuator_dt",
        "tau_init_max",
        "probe_log_step",
        "gain_convergence_tolerance",
        "max_lambda_central_ratio",
        "epsilon_place",
        "epsilon_kl",
        "command_kl",
        "minimum_cost_ratio",
        "feedback_gain",
        "max_log_step",
        "energy_budget",
        "command_separation_margin_kl",
    ):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"rnn_arm.{key} must be finite and positive")
    for key in (
        "stationarity_ks_tolerance",
        "family_ks_tolerance",
        "task_min_score",
        "confidence",
        "minimum_preparation_fraction",
        "minimum_evaluation_reliability_fraction",
    ):
        if not 0 < cfg[key] < 1:
            raise ValueError(f"invalid fraction rnn_arm.{key}")
    if (
        cfg["reach_task_time_constant"] <= cfg["task_time_constant"]
        or cfg["probe_log_step"] > cfg["max_log_step"]
        or cfg["diagnostic_burnin_multiplier"] <= 1
    ):
        raise ValueError("invalid task times or local probe exceeding the action limit")
    if (
        cfg["minimum_active_units"] > cfg["hidden_size"]
        or cfg["minimum_tail_units"] > cfg["hidden_size"]
        or cfg["minimum_evaluation_seeds"] > cfg["evaluation_seeds"]
        or not 0
        < cfg["beta_resolution_floor"]
        < cfg["command_beta_max"]
        < cfg["beta_fit_upper"]
        or not 0 <= cfg["max_boundary_hit_fraction"] < 1
        or cfg["actuator_log_margin"] < 0
        or not np.isfinite(cfg["zeta_star_act"])
        or cfg["weight_decay"] < 0
    ):
        raise ValueError(
            "invalid population, resolution, reliability or actuator configuration"
        )
    for key in (
        "fisher_information_cap",
        "steerability_floor",
        "upper_beta_margin",
        "task_noninferiority_margin",
        "disturbed_task_noninferiority_margin",
        "task_retention_margin",
    ):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"invalid positive requirement rnn_arm.{key}")
    cfg.update(
        confirmatory=False,
        run_role=(
            "rnn_candidate_bank" if cfg.get("candidate_bank_only", False)
            else "rnn_preparation" if cfg.get("preparation_only", False) else "rnn_arm"
        ),
        arm_contract=RNN_ARM_CONTRACT,
        fisher_contract=FISHER_CONTRACT,
        readout_contract=READOUT_CONTRACT,
        claim_contract=TASK_CLAIM_CONTRACT,
        law_estimator=law_estimator(cfg),
        support_contract=SUPPORT_CONTRACT,
        bank_contract=BANK_CONTRACT,
        placement_resolution_contract="equivalence_on_difference_pending_dependence_calibration",
        control_chart="z=log(eta_G); empirically measured beta response",
        population_estimand=population_contract(cfg),
        optimizer_rate_contract=optimizer_rate_contract(cfg),
        increment_sample_interval=16,
        increment_max_snapshots=16,
        closure_beta_max=2.0,
    )
    cfg["task_design"] = task_design(cfg)
    # Stage runners replace this origin-only bound with their full campaign budget.
    origin_updates = cfg["train_steps"] + cfg["frozen_settle_steps"] + 2 * cfg["measurement_steps"]
    cfg["budget"] = dict(
        maximum_optimizer_updates=len(cfg["control_values"]) * cfg["selection_seeds"] * origin_updates,
        by_stage={"origins": len(cfg["control_values"]) * cfg["selection_seeds"] * origin_updates},
        forward_only_readout_and_scoring_batches_not_in_update_count=True,
        no_automatic_retries_or_ladder_extension=True,
    )
    return cfg


class Budget:
    def __init__(self, cfg):
        self.maximum = cfg["budget"]["maximum_optimizer_updates"]
        self.used = 0
        self.completed = 0
        self.attempted = 0

    def reserve(self, n):
        if self.used + n > self.maximum:
            raise RuntimeError(
                "registered RNN update budget exhausted; no automatic extension"
            )
        self.used += n


def new_actuator(model, cfg, eta, seed):
    physical = {
        **cfg,
        "tau_min": cfg["actuator_tau_min"],
        "tau_max": cfg["actuator_tau_max"],
    }
    return _make_actuator(model, physical, eta, seed)


def batch(cfg, device, seed, *, size=None, scored=None, burnin=None,
          split="train", cutoff=None, future=False):
    torch = _torch()
    burn = cfg["task_design"]["burnin_input_steps"] if burnin is None else burnin
    if cfg.get("dataset", "synthetic") == "electricity":
        x, y = real_batch(cfg, size or cfg["batch_size"], burn + (scored or 1),
                          max(cfg["forecast_horizons"]), seed, split=split,
                          cutoff=cutoff, future=future, horizons=cfg["forecast_horizons"])
        return torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn(
        size or cfg["batch_size"],
        burn + (scored or cfg["scored_input_steps"]),
        cfg["input_dim"],
        generator=gen,
    ).to(device)
    a = torch.exp(
        -1
        / torch.tensor(
            [cfg["task_time_constant"], cfg["reach_task_time_constant"]], device=device
        )
    )
    target = torch.zeros(x.shape[0], 2, device=device)
    ys = []
    for step in range(x.shape[1]):
        target = a * target + (1 - a) * torch.tanh(x[:, step, 0, None])
        ys.append(target)
    return x, torch.stack(ys, dim=1)


def new_state(cfg, device, eta, seed):
    torch = _torch()
    model = _build_free_gate_rnn(
        cfg["input_dim"],
        cfg["hidden_size"],
        cfg["recurrent_scale"],
        1.0,
        device,
        seed,
        tau_init_max=cfg["tau_init_max"],
        gate_input_scale=cfg["gate_input_scale"],
        gate_recurrent_scale=cfg["gate_recurrent_scale"],
        gate_tau_max=cfg.get("gate_tau_max"),
    )
    model.long_readout = torch.nn.Linear(cfg["hidden_size"], 1).to(device)
    for param in model.long_readout.parameters():
        param.requires_grad_(cfg.get("adaptive_readouts", False))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    return {
        "model": model,
        "optimizer": optimizer,
        "actuator": new_actuator(model, cfg, eta, seed + 70000),
        "step": 0,
        "seed": seed,
        "device": device,
        "origin_control": float(eta),
        "cohort": np.ones(cfg["hidden_size"], dtype=bool),
        "previous": np.ones(cfg["hidden_size"], dtype=bool),
        "gradient_history": [],
    }


def clone_state(state, cfg):
    model, optimizer = copy.deepcopy((state["model"], state["optimizer"]))
    actuator = new_actuator(model, cfg, state["actuator"].eta_g, state["seed"] + 70000)
    actuator.generator.set_state(state["actuator"].generator.get_state().clone())
    return {
        **state,
        "model": model,
        "optimizer": optimizer,
        "actuator": actuator,
        "cohort": state["cohort"].copy(),
        "previous": state["previous"].copy(),
        "gradient_history": list(state.get("gradient_history", [])),
    }


def save_checkpoint(state, path, cfg, *, failure=None):
    torch = _torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arm_contract": RNN_ARM_CONTRACT,
        "model": _cpu_tree(state["model"].state_dict()),
        "optimizer": _cpu_tree(state["optimizer"].state_dict()),
        "requires_grad": {
            k: p.requires_grad for k, p in state["model"].named_parameters()
        },
        "actuator_rng": state["actuator"].generator.get_state(),
        "eta_g": state["actuator"].eta_g,
        "step": state["step"],
        "seed": state["seed"],
        "cohort": state["cohort"],
        "previous": state["previous"],
        "config": cfg,
        "gradient_history": state.get("gradient_history", []),
    }
    if failure is not None:
        payload.update(
            purpose="failure_forensics_not_a_restart_checkpoint",
            failure=failure,
            gradients={name: p.grad.detach().cpu() if p.grad is not None else None
                       for name, p in state["model"].named_parameters()},
            torch_cpu_rng=torch.get_rng_state(),
            torch_device_rng=(torch.cuda.get_rng_state(state["device"])
                              if str(state["device"]).startswith("cuda") else None),
        )
    with gzip.open(path, "wb") as handle:
        torch.save(payload, handle)


class TrainingNumericsError(FloatingPointError):
    """Fatal numerical failure with the original seed and update identity."""

    def __init__(self, details):
        self.details = details
        super().__init__(f"nonfinite {details['stage']}; seed={details['seed']} "
                         f"completed_updates={details['completed_updates']} "
                         f"eta_G={details['control_value']}; no silent retry")


def _all_finite(tensors):
    torch = _torch()
    flags = {}
    # AdamW can keep step counters on CPU while moments live on CUDA.
    for value in tensors:
        if value is not None:
            flags.setdefault(value.device, []).append(torch.isfinite(value).all())
    return all(bool(torch.stack(group).all()) for group in flags.values())


def _tensor_health(tensor):
    torch = _torch()
    value = tensor.detach()
    finite = torch.isfinite(value)
    selected = value[finite]
    return dict(elements=value.numel(), nonfinite=int((~finite).sum().cpu()),
                maximum_finite_magnitude=float(selected.abs().max().cpu()) if selected.numel() else None)


def _training_failure(state, stage, loss, cfg, budget, call_start, reserved):
    parameters = dict(state["model"].named_parameters())
    details = dict(stage=stage, seed=int(state["seed"]), control_value=state["actuator"].eta_g,
                   completed_updates=int(state["step"]), attempted_update=int(state["step"])+1,
                   minibatch_seed=int(state["seed"])+10000000+int(state["step"]),
                   context=state.get("training_context", {}), loss=str(float(loss.detach().cpu())),
                   successful_updates_this_call=int(state["step"])-call_start,
                   updates_reserved_for_call=reserved, reserved_campaign_updates=budget.used,
                   parameters={name: _tensor_health(p) for name, p in parameters.items()},
                   gradients={name: _tensor_health(p.grad) for name, p in parameters.items() if p.grad is not None},
                   optimizer={name: {key: _tensor_health(value) for key, value in state["optimizer"].state.get(p, {}).items()
                                     if _torch().is_tensor(value)} for name, p in parameters.items()},
                   gradient_clip_max_norm=cfg.get("gradient_clip_max_norm"),
                   last_gradient_diagnostics=state.get("last_gradient_diagnostics"),
                   policy=("halt; only prospectively declared finite-gradient clipping; no repair of NaN/Inf, step skip, seed substitution or retry"
                           if cfg.get("gradient_clip_max_norm") is not None else
                           "halt; no clipping, step skip, seed substitution or automatic retry"))
    prefix = state.get("failure_prefix")
    if prefix is not None:
        prefix = Path(prefix)
        report = prefix.with_name(prefix.name+"_training_failure.json")
        checkpoint = prefix.with_name(prefix.name+"_training_failure.pt.gz")
        details.update(report_path=str(report), checkpoint_path=str(checkpoint))
        if cfg.get("gradient_clip_max_norm") is not None:
            history_path = prefix.with_name(prefix.name+"_gradient_history.npz")
            save_arrays(history_path, **_gradient_arrays(state),
                        training_control=np.asarray(state["actuator"].eta_g),
                        training_seed=np.asarray(state["seed"]))
            details["gradient_history_path"] = str(history_path)
        write_json(report, details)
        try:
            save_checkpoint(state, checkpoint, cfg, failure=details)
        except (OSError, RuntimeError) as error:
            details["checkpoint_error"] = str(error)
            write_json(report, details)
    raise TrainingNumericsError(details)


def _clip_finite_gradients(parameters, max_norm):
    """One global scale, exact no-op below the cap, stable for finite huge grads.

    Ordinary norms use device reductions. If a float32 reduction overflows,
    rescale by the largest entry before reducing; never turn infinity into a
    zero update. Python double arithmetic combines the small per-tensor norms.
    """
    torch = _torch()
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads or not np.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("clipping needs gradients and a finite positive cap")
    if not _all_finite(grads):
        raise FloatingPointError("nonfinite gradients cannot be repaired by clipping")
    norms = torch.stack([torch.linalg.vector_norm(g) for g in grads]).cpu().tolist()
    fallback = not all(math.isfinite(n) for n in norms)
    if fallback:
        largest = float(torch.stack([g.abs().max() for g in grads]).max().cpu())
        scaled = torch.stack([torch.linalg.vector_norm(g/largest) for g in grads]).cpu().tolist()
        total = largest * math.hypot(*scaled)
    else:
        total = math.hypot(*norms)
    scale = min(1.0, max_norm / total) if total else 1.0
    if scale < 1.0:
        with torch.no_grad():
            for grad in grads:
                grad.mul_(scale)
    return dict(norm=total, scale=scale, stable_norm_fallback=fallback)


def _gradient_arrays(state):
    records = np.asarray(state.get("gradient_history", []), float).reshape(-1, 4)
    return dict(gradient_steps=records[:, 0].astype(np.int64),
                gradient_norms=records[:, 1], gradient_scales=records[:, 2],
                gradient_norm_fallback=records[:, 3].astype(bool),
                gradient_context=np.asarray(json.dumps(state.get("training_context", {}), sort_keys=True)),
                origin_control=np.asarray(state.get("origin_control", state["actuator"].eta_g)))


def train(state, n, cfg, budget):
    torch = _torch()
    budget.reserve(n)
    model, optimizer, actuator = state["model"], state["optimizer"], state["actuator"]
    call_start = int(state["step"])
    burn = cfg["task_design"]["burnin_input_steps"]
    for _ in range(n):
        budget.attempted += 1
        x, y = batch(cfg, state["device"], state["seed"] + 10000000 + state["step"],
                     split=state.get("data_train_split", "train"), cutoff=state.get("data_cutoff"))
        optimizer.zero_grad(set_to_none=True)
        start = -1 if cfg.get("dataset", "synthetic") == "electricity" else burn
        if cfg.get("adaptive_readouts", False):
            h = model.hidden_states(x)[:, start:]
            prediction = torch.cat([model.readout(h), model.long_readout(h)], dim=-1)
            scale = prediction.new_tensor(cfg["task_design"]["reference_variances"])
            loss = ((prediction - y[:, start:])**2 / scale).mean()
        else:
            loss = torch.nn.functional.mse_loss(model(x)[:, start:, 0], y[:, start:, 0])
        if not torch.isfinite(loss):
            _training_failure(state, "training loss", loss, cfg, budget, call_start, n)
        loss.backward()
        if not _all_finite(p.grad for p in model.parameters()):
            _training_failure(state, "backward gradients", loss, cfg, budget, call_start, n)
        if cfg.get("gradient_clip_max_norm") is not None:
            clipping = _clip_finite_gradients(model.parameters(), cfg["gradient_clip_max_norm"])
            state["last_gradient_diagnostics"] = clipping
            state.setdefault("gradient_history", []).append((state["step"] + 1,
                clipping["norm"], clipping["scale"], clipping["stable_norm_fallback"]))
        actuator.pre_optimizer_step(state["step"])
        optimizer.step()
        if not _all_finite([*model.parameters(), *(value for entry in optimizer.state.values()
                                                 for value in entry.values() if torch.is_tensor(value))]):
            _training_failure(state, "optimizer state or parameters", loss, cfg, budget, call_start, n)
        actuator(state["step"])
        if not _all_finite([model.gate_logit]):
            _training_failure(state, "post-actuator gate", loss, cfg, budget, call_start, n)
        state["step"] += 1
        budget.completed += 1
        interval = state.get("training_progress_interval", 0)
        if interval and state["step"] % interval == 0:
            print(f"inspection seed={state['seed']} completed_updates={state['step']} "
                  f"loss={float(loss.detach().cpu()):.8g}", flush=True)


def score(state, cfg, seed, *, burnin=None):
    torch = _torch()
    target, pred = [], []
    burn = cfg["task_design"]["burnin_input_steps"] if burnin is None else burnin
    # Diagnostic warm-ups share the same input suffix and target trajectory.
    history = burn if burnin is None else cfg["task_design"]["burnin_input_steps"] * cfg["diagnostic_burnin_multiplier"]
    with torch.no_grad():
        for i in range(cfg["evaluation_batches"]):
            x, y = batch(cfg, state["device"], seed + i, burnin=history,
                         split=state.get("data_score_split", cfg.get("real_score_split", "development")),
                         cutoff=state.get("data_score_cutoff"),
                         future=state.get("data_score_cutoff") is not None)
            x, y = x[:, history - burn:], y[:, history - burn:]
            start = -1 if cfg.get("dataset", "synthetic") == "electricity" else burn
            h = state["model"].hidden_states(x)[:, start:]
            predicted = torch.cat(
                [state["model"].readout(h), state["model"].long_readout(h)], dim=-1
            )
            target.append(y[:, start:].cpu().numpy().reshape(-1, 2))
            pred.append(predicted.cpu().numpy().reshape(-1, 2))
    raw = np.array([np.concatenate(target), np.concatenate(pred)])
    return task_scores(*raw, cfg["task_design"]["reference_variances"]), raw


def snapshot(state, cfg):
    torch = _torch()
    burn = cfg["task_design"]["burnin_input_steps"]
    x, _ = batch(
        cfg,
        state["device"],
        cfg["seed"] + 30000000,
        size=cfg["probe_batch_size"],
        scored=cfg["probe_scored_steps"],
        split=cfg.get("real_probe_split", "probe"),
    )
    with torch.no_grad():
        diag = state["model"].transport_diagnostics(x)
    diag = {k: v[:, burn:] for k, v in diag.items()}
    tau = transport_time_constants(diag["gates"].cpu().numpy())
    rates, rms, info = _projected_adamw_neuron_rates(
        state["model"],
        state["optimizer"],
        diag,
        cfg["learning_rate"],
        cfg["rayleigh_samples"],
    )
    return tau, rates, rms, info


def measure(state, cfg, budget, archive=None):
    state["actuator"].reset_diagnostics()
    snapshots = []
    for _ in range(cfg["measurement_snapshots"]):
        train(
            state, cfg["measurement_steps"] // cfg["measurement_snapshots"], cfg, budget
        )
        tau, rates, rms, info = snapshot(state, cfg)
        snapshots.append(tau)
    result, arrays = window_law(
        snapshots, rms, rates, state["cohort"], state["previous"], cfg
    )
    result["optimizer_state_complete"] = bool(info["optimizer_state_complete"])
    result["boundary_hit_fraction"] = state["actuator"].boundary_hit_fraction
    result["valid"] = bool(
        result["valid"]
        and result["optimizer_state_complete"]
        and result["boundary_hit_fraction"] <= cfg["max_boundary_hit_fraction"]
    )
    result["step"] = state["step"]
    if cfg.get("gradient_clip_max_norm") is not None:
        gradients = _gradient_arrays(state)
        arrays.update(gradients, training_control=np.asarray(state["actuator"].eta_g),
                      training_seed=np.asarray(state["seed"]))
        result.update(gradient_diagnostics(gradients["gradient_norms"], gradients["gradient_scales"]))
    if cfg.get("gate_tau_max") is not None:
        cap = cfg["gate_tau_max"]
        tau = np.asarray(arrays["tau_all"], float)
        floor = state["model"].gate_floor
        effective_cap = 1.0 / -math.log1p(-floor)
        # Near-boundary mass is a display band, never a validity threshold.
        result.update(gate_tau_max=cap, gate_floor=floor,
                      transport_boundary_fraction=float(np.mean(tau >= cap*(1-cfg["gate_boundary_fraction"]))),
                      transport_ceiling_fraction=float(np.mean(tau >= effective_cap*(1-1e-12))),
                      transport_cap_violation_fraction=float(np.mean(tau > cap*(1+1e-12))))
        arrays.update(gate_floor=np.asarray(floor), gate_tau_max=np.asarray(cap))
    state["previous"] = population_mask(arrays, cfg).copy()
    if archive is not None:
        save_arrays(archive, **arrays)
    if cfg.get("gradient_clip_max_norm") is not None:
        state["gradient_history"] = []
    return result, arrays


