"""Controlled-injection RNN validation for the reach--sensitivity front.

This is the causal controlled-injection experiment. Unlike ``emergent``, beta is
not left to a weak black-box knob. For each target beta we add an explicit
spectral injection/anchor to a realistic multi-gate RNN, train it with AdamW on
the same horizon-task family, and then measure the realized GELR beta and
learnability horizon.

The experiment is controlled but not fake:

  - the RNN is trained end-to-end with AdamW;
  - the gates remain trainable;
  - an optional base-transport anchor steers the learning dynamics so the front
    coordinate is identifiable;
  - the learned/realized beta is always measured after training from dynamic
    gate trajectories, with AdamW's Rayleigh amplitude checked separately.

This is the right validation workhorse when the question is whether different
points on the Pareto front produce different trained networks with different
reach--Fisher trade-offs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rstlib.core.forced_spectrum import gate_biases_from_quantiles, matched_quantiles
from rstlib.core.front_instruments import (
    fit_psd_fisher_matrix,
    friedman_rafsky_divergence_1d,
)
from rstlib.core.io_utils import save_arrays, write_csv, write_json
from rstlib.core.learnability import effective_rank, horizon_inv_beta_slope, horizon_logN_slope, kappa_alpha
from rstlib.core.measurement import (
    fit_gamma,
    quadratic_fisher_fit,
    symmetric_kl_spectra,
    truncated_pareto_fisher,
)
from rstlib.experiments.controlled_diagnostics import conditional_diag_gate_lyapunov
from rstlib.experiments.emergent import (
    _build_free_gate_rnn,
    _estimate_model_beta,
    _make_delay_batch,
    _select_device,
    _torch,
)


def _linspace(lo: float, hi: float, num: int) -> list[float]:
    return [float(x) for x in np.linspace(float(lo), float(hi), int(num))]


def _geomspace_int(lo: float, hi: float, num: int) -> list[int]:
    vals = np.geomspace(float(lo), float(hi), int(num))
    return sorted({max(1, int(round(v))) for v in vals})


def _controlled_cfg(config: dict) -> dict:
    spectrum = config.get("spectrum", {})
    theory = config.get("theory", {})
    prof = config.get("profile", {})
    rnn = config.get("rnn", {})
    defaults = {
        "beta_min": float(spectrum.get("beta_min", 0.25)),
        "beta_max": float(spectrum.get("beta_max", 0.95)),
        "num_beta": int(spectrum.get("num_beta", 7)),
        "hidden_size": int(rnn.get("hidden_size", spectrum.get("hidden_size", 64))),
        "input_dim": int(rnn.get("input_dim", 4)),
        "sequence_length": int(rnn.get("sequence_length", 96)),
        "base_delay": int(rnn.get("delay", 8)),
        "task_type": "kernel_memory",
        "base_train_steps": int(rnn.get("train_steps", 200)),
        "horizon_train_steps": int(rnn.get("train_steps", 200)),
        "batch_size": int(rnn.get("batch_size", 16)),
        "learning_rate": float(rnn.get("learning_rate", 3e-3)),
        "weight_decay": float(rnn.get("weight_decay", 1e-2)),
        "recurrent_scale": float(rnn.get("recurrent_scale", 0.7)),
        "gate_input_scale": 0.1,
        "gate_recurrent_scale": 0.1,
        "gate_mode": str(rnn.get("gate_mode", "anchored")),
        "anchor_weight": float(rnn.get("anchor_weight", 0.3)),
        "beta_estimator": str(rnn.get("beta_estimator", "truncated_mle")),
        "gelr_support": str(rnn.get("gelr_support", "configured")),
        "gelr_active_floor": 0.0,
        "gelr_probe_batch_size": 16,
        "gelr_probe_sequence_length": int(rnn.get("sequence_length", 96)),
        "gelr_rayleigh_samples": 64,
        "tau_min": float(spectrum.get("tau_min", 1.0)),
        "tau_max": float(spectrum.get("tau_max", 200.0)),
        "tail_fraction": float(spectrum.get("tail_fraction", 0.3)),
        "lag_min": 2,
        "lag_max": int(rnn.get("sequence_length", 96)) // 2,
        "num_lags": 7,
        "sample_budget_n": 24,
        "sample_budget_n2": 48,
        "horizon_threshold": 0.5,
        "min_effective_rank": 3.0,
        "beta_error_tol": 0.12,
        "stationary_window": int(rnn.get("stationary_window", 4)),
        "stationary_rel_tol": float(rnn.get("stationary_rel_tol", 0.05)),
        "gamma": float(theory.get("gamma", 2.5)),
        "reference_gamma": 2.0,
        "alpha_jump": float(theory.get("alpha_jump", 1.5)),
        "num_replicas": 1,
        "front_beta_upper": 0.98,
        "endpoint_beta_targets": [0.90, 1.00, 1.10],
        "scalar_fisher_method": "kde",
        "scalar_fisher_min_scales": 3,
        "scalar_fisher_max_neighbors": 4,
        "scalar_fisher_max_delta_beta": 0.45,
        "scalar_fisher_max_relative_rmse": 0.50,
        "scalar_fisher_max_noise_fraction": 0.75,
        "scalar_fisher_positive_control_log_widths": [2.0, 4.0, 6.0],
        "scalar_fisher_positive_control_beta": 0.01,
        "scalar_fisher_positive_control_delta": 0.01,
        "scalar_fisher_positive_control_samples": 2048,
        "scalar_fisher_positive_control_repetitions": 3,
        "scalar_fisher_positive_control_max_relative_error": 0.50,
        "fim_enabled": True,
        "fim_num_targets": 2,
        "fim_beta_coordinate_scale": 0.08,
        "fim_log_recurrent_coordinate_scale": 0.12,
        "fim_radii": [0.5, 1.0],
        "fim_directions": [
            [1.0, 0.0], [-1.0, 0.0],
            [0.0, 1.0], [0.0, -1.0],
            [0.7071067811865476, 0.7071067811865476],
            [-0.7071067811865476, -0.7071067811865476],
            [0.7071067811865476, -0.7071067811865476],
            [-0.7071067811865476, 0.7071067811865476],
        ],
        "fim_max_relative_rmse": 0.50,
        "fim_max_loo_relative_rmse": 0.75,
        "fim_max_psd_projection": 0.35,
        "fim_max_tie_fraction": 0.05,
        "fim_max_radius_relative_spread": 0.50,
        "fim_max_sign_asymmetry": 0.50,
        "fim_min_eigenvalue": 1e-8,
        "fim_min_boundary_selection_probability": 0.90,
        "lyapunov_enabled": True,
        "lyapunov_trajectories": 4,
        "lyapunov_steps": 1024,
        "lyapunov_washout": 128,
        "lyapunov_convergence_stride": 64,
        "lyapunov_convergence_tol": 0.02,
        "lyapunov_equivalence_margin": 0.08,
        "lyapunov_crossing_window": 0.30,
        "lyapunov_bootstrap": 1000,
        "navigation_requirements": [],
        "navigation_requirements_frozen": False,
        "task_noninferiority_margin": 0.04,
        "inference_confidence": 0.95,
        "inference_bootstrap": 2000,
        "minimum_valid_replica_fraction": 0.75,
        "claim_alpha_allocation": {"module_2a": 0.025, "module_2b": 0.0125, "module_2c": 0.0125},
        "confirmatory": False,
        "preregistration_frozen": False,
        "device": str(rnn.get("device", "auto")),
        "num_threads": int(rnn.get("num_threads", 1)),
        "seed": int(prof.get("seed", 0)),
        "profile_name": str(prof.get("name", "unknown")),
    }
    defaults.update(config.get("controlled", {}))
    return defaults


def _build_controlled_rnn(
    *,
    input_dim: int,
    hidden_size: int,
    gate_biases: list[float],
    recurrent_scale: float,
    gate_input_scale: float,
    gate_recurrent_scale: float,
    gate_mode: str,
    device: Any,
    seed: int,
):
    torch = _torch()
    model = _build_free_gate_rnn(
        input_dim,
        hidden_size,
        recurrent_scale,
        gate_bias_spread=1.0,
        device=device,
        seed=seed,
        gate_init="gaussian",
        gate_input_scale=gate_input_scale,
        gate_recurrent_scale=gate_recurrent_scale,
    )
    with torch.no_grad():
        model.gate_logit.copy_(
            torch.tensor(gate_biases, dtype=torch.float32, device=device)
        )
    if gate_mode == "frozen":
        model.gate_logit.requires_grad_(False)
        model.w_gate.requires_grad_(False)
        model.u_gate.requires_grad_(False)
    elif gate_mode != "anchored":
        raise ValueError("gate_mode must be 'anchored' or 'frozen'")
    return model


def _gelr_beta(
    model,
    optimizer,
    lr: float,
    cfg: dict,
    *,
    measure_optimizer: bool = True,
) -> tuple[float, dict]:
    return _estimate_model_beta(
        model,
        optimizer,
        lr,
        cfg,
        measure_optimizer=measure_optimizer,
    )


def _train_task(
    *,
    model,
    optimizer,
    cfg: dict,
    delay: int,
    sample_budget: int | None,
    device: Any,
    seed: int,
    anchor_biases=None,
    monitor=None,
) -> tuple[float, float]:
    torch = _torch()
    batch = int(sample_budget) if sample_budget is not None else int(cfg["batch_size"])
    seq_len = int(cfg["sequence_length"])
    input_dim = int(cfg["input_dim"])
    steps = int(cfg["horizon_train_steps"] if sample_budget is not None else cfg["base_train_steps"])
    start = min(delay, seq_len - 1)
    x_fixed = y_fixed = None
    task_type = str(cfg.get("task_type", "linear_copy"))
    if sample_budget is not None:
        x_fixed, y_fixed = _make_delay_batch(
            batch, seq_len, delay, input_dim, device, seed + 1, task_type=task_type
        )

    def loss_for(batch_seed: int):
        nonlocal x_fixed, y_fixed
        if sample_budget is None:
            x, y = _make_delay_batch(
                batch, seq_len, delay, input_dim, device, batch_seed, task_type=task_type
            )
        else:
            x, y = x_fixed, y_fixed
        pred = model(x)
        loss = torch.nn.functional.mse_loss(pred[:, start:, :], y[:, start:, :])
        if anchor_biases is not None and model.gate_logit.requires_grad:
            # The controlled injection anchors the base transport chart. Under
            # the bounded-Lambda sandwich, AdamW changes GELR amplitude but not
            # the asymptotic temporal spectrum, so no Lambda compensation enters.
            loss = loss + float(cfg["anchor_weight"]) * torch.mean(
                (model.gate_logit - anchor_biases) ** 2
            )
        return loss

    with torch.no_grad():
        initial = float(loss_for(seed + 10_000).detach().cpu())
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(seed + step)
        loss.backward()
        optimizer.step()
        if monitor is not None:
            monitor(step)
    with torch.no_grad():
        final = float(loss_for(seed + 20_000).detach().cpu())
    return initial, final


def _heldout_r2(model, cfg: dict, lag: int, device: Any, seed: int) -> float:
    torch = _torch()
    batch = max(8, int(cfg["batch_size"]))
    seq_len = int(cfg["sequence_length"])
    input_dim = int(cfg["input_dim"])
    start = min(lag, seq_len - 1)
    task_type = str(cfg.get("task_type", "linear_copy"))
    with torch.no_grad():
        x, y = _make_delay_batch(batch, seq_len, lag, input_dim, device, seed, task_type=task_type)
        pred = model(x)[:, start:, 0].reshape(-1).detach().cpu().numpy()
        target = y[:, start:, 0].reshape(-1).detach().cpu().numpy()
    target = target - target.mean()
    pred = pred - pred.mean()
    denom = float(np.dot(target, target) * np.dot(pred, pred))
    if denom <= 0:
        return 0.0
    return float(min(max(np.dot(pred, target) ** 2 / (denom + 1e-30), 0.0), 1.0))


def _horizon_from_curve(per_lag: list[tuple[int, float]], threshold: float) -> float:
    valid = [(l, r) for l, r in per_lag if r == r]
    if not valid:
        return float("nan")
    valid.sort(key=lambda t: t[0])
    above = [i for i, (_, r) in enumerate(valid) if r >= threshold]
    if not above:
        return float(valid[0][0])
    i = above[-1]
    l_i, r_i = valid[i]
    if i + 1 < len(valid) and valid[i + 1][1] < threshold:
        l_j, r_j = valid[i + 1]
        f = (r_i - threshold) / (r_i - r_j + 1e-12)
        return float(math.exp(math.log(l_i) + f * (math.log(l_j) - math.log(l_i))))
    return float(l_i)


def _train_control_probe_law(
    *,
    cfg: dict,
    quantiles: list[float],
    beta_target: float,
    recurrent_scale: float,
    device: Any,
    seed: int,
) -> tuple[float, np.ndarray]:
    """Train one matched perturbation branch and return its realized law."""
    torch = _torch()
    _, _, biases = gate_biases_from_quantiles(
        beta=float(beta_target),
        quantiles=quantiles,
        tau_min=float(cfg["tau_min"]),
        tau_max=float(cfg["tau_max"]),
    )
    model = _build_controlled_rnn(
        input_dim=int(cfg["input_dim"]),
        hidden_size=int(cfg["hidden_size"]),
        gate_biases=biases,
        recurrent_scale=float(recurrent_scale),
        gate_input_scale=float(cfg["gate_input_scale"]),
        gate_recurrent_scale=float(cfg["gate_recurrent_scale"]),
        gate_mode=str(cfg["gate_mode"]),
        device=device,
        seed=int(seed),
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    anchor = torch.tensor(biases, dtype=torch.float32, device=device)
    _train_task(
        model=model,
        optimizer=optimizer,
        cfg=cfg,
        delay=int(cfg["base_delay"]),
        sample_budget=None,
        device=device,
        seed=int(seed),
        anchor_biases=anchor if str(cfg["gate_mode"]) == "anchored" else None,
    )
    beta_hat, info = _gelr_beta(
        model, optimizer, float(cfg["learning_rate"]), cfg
    )
    return float(beta_hat), np.asarray(info["tau_gelr"], dtype=float)


def _estimate_control_chart_fim(
    *,
    cfg: dict,
    quantiles: list[float],
    beta_target: float,
    base_tau: np.ndarray,
    device: Any,
    seed: int,
) -> dict:
    """Estimate a two-coordinate FIM around one trained operating point.

    The declared dimensionless chart is

    ``xi_1 -> beta_target + beta_scale * xi_1`` and
    ``xi_2 -> recurrent_scale * exp(log_recurrent_scale * xi_2)``.

    This is a conditional FIM on that placement-control chart, not an estimate
    of every entry of the manuscript's mesoscopic ``F_omega``.
    """
    directions = np.asarray(cfg["fim_directions"], dtype=float)
    radii = [float(value) for value in cfg["fim_radii"]]
    if directions.ndim != 2 or directions.shape[1] != 2:
        raise ValueError("fim_directions must be an M by 2 array")
    rows = []
    branch_spectra: list[np.ndarray] = []
    displacements = []
    divergences = []
    radius_indices = []
    beta_scale = float(cfg["fim_beta_coordinate_scale"])
    recurrent_coordinate_scale = float(cfg["fim_log_recurrent_coordinate_scale"])
    recurrent_base = float(cfg["recurrent_scale"])
    for radius_index, radius in enumerate(radii):
        for direction_index, direction in enumerate(directions):
            displacement = radius * direction
            branch_target = float(beta_target + beta_scale * displacement[0])
            branch_recurrent = float(
                recurrent_base * math.exp(recurrent_coordinate_scale * displacement[1])
            )
            if branch_target <= 0.0:
                continue
            branch_beta, branch_tau = _train_control_probe_law(
                cfg=cfg,
                quantiles=quantiles,
                beta_target=branch_target,
                recurrent_scale=branch_recurrent,
                device=device,
                # Common random numbers isolate the declared control change.
                seed=int(seed),
            )
            estimate = friedman_rafsky_divergence_1d(
                np.log(np.asarray(base_tau, dtype=float)),
                np.log(branch_tau),
            )
            displacements.append(displacement)
            divergences.append(float(estimate["divergence"]))
            radius_indices.append(radius_index)
            branch_spectra.append(branch_tau)
            rows.append({
                "radius_index": int(radius_index),
                "direction_index": int(direction_index),
                "radius": radius,
                "u_beta_normalized": float(displacement[0]),
                "u_recurrent_normalized": float(displacement[1]),
                "branch_beta_target": branch_target,
                "branch_recurrent_scale": branch_recurrent,
                "branch_beta_hat": branch_beta,
                "d_alpha": float(estimate["divergence"]),
                "d_alpha_raw": float(estimate["divergence_raw"]),
                "quadratic_response": float(estimate["quadratic_response"]),
                "cross_edges": int(estimate["cross_edges"]),
                "tie_fraction": float(estimate["tie_fraction"]),
            })

    fit = fit_psd_fisher_matrix(
        np.asarray(displacements, dtype=float),
        np.asarray(divergences, dtype=float),
    )
    displacement_array = np.asarray(displacements, dtype=float)
    divergence_array = np.asarray(divergences, dtype=float)
    radius_index_array = np.asarray(radius_indices, dtype=int)
    radius_matrices = []
    for radius_index in range(len(radii)):
        mask = radius_index_array == radius_index
        radius_fit = fit_psd_fisher_matrix(
            displacement_array[mask], divergence_array[mask]
        )
        if radius_fit["resolved"] and np.all(np.isfinite(radius_fit["matrix"])):
            radius_matrices.append(np.asarray(radius_fit["matrix"], dtype=float))
    radius_spreads = []
    for left in range(len(radius_matrices)):
        for right in range(left + 1, len(radius_matrices)):
            scale = max(
                0.5 * (
                    float(np.linalg.norm(radius_matrices[left], ord="fro"))
                    + float(np.linalg.norm(radius_matrices[right], ord="fro"))
                ),
                np.finfo(float).eps,
            )
            radius_spreads.append(float(
                np.linalg.norm(radius_matrices[left] - radius_matrices[right], ord="fro")
                / scale
            ))
    radius_relative_spread = max(radius_spreads, default=float("nan"))

    sign_differences = []
    sign_scales = []
    used_pairs = set()
    quadratic_responses = 2.0 * divergence_array
    for left, displacement in enumerate(displacement_array):
        for right in range(left + 1, displacement_array.shape[0]):
            if radius_index_array[left] != radius_index_array[right]:
                continue
            if not np.allclose(displacement_array[right], -displacement, atol=1e-10):
                continue
            pair = (left, right)
            if pair in used_pairs:
                continue
            used_pairs.add(pair)
            sign_differences.append(float(
                quadratic_responses[left] - quadratic_responses[right]
            ))
            sign_scales.append(float(
                0.5 * (quadratic_responses[left] + quadratic_responses[right])
            ))
    sign_asymmetry = (
        float(
            np.sqrt(np.mean(np.square(sign_differences)))
            / max(np.sqrt(np.mean(np.square(sign_scales))), np.finfo(float).eps)
        )
        if sign_differences else float("nan")
    )
    eigenvalues = np.asarray(fit["eigenvalues"], dtype=float)
    maximum_tie = max((row["tie_fraction"] for row in rows), default=float("inf"))
    loo = float(fit["leave_one_out_relative_rmse"])
    resolved = bool(
        fit["resolved"]
        and eigenvalues.size == 2
        and np.all(eigenvalues > float(cfg["fim_min_eigenvalue"]))
        and float(fit["relative_rmse"]) <= float(cfg["fim_max_relative_rmse"])
        and math.isfinite(loo)
        and loo <= float(cfg["fim_max_loo_relative_rmse"])
        and float(fit["psd_projection_relative_change"]) <= float(cfg["fim_max_psd_projection"])
        and maximum_tie <= float(cfg["fim_max_tie_fraction"])
        and math.isfinite(radius_relative_spread)
        and radius_relative_spread <= float(cfg["fim_max_radius_relative_spread"])
        and math.isfinite(sign_asymmetry)
        and sign_asymmetry <= float(cfg["fim_max_sign_asymmetry"])
    )
    return {
        "rows": rows,
        "branch_spectra": branch_spectra,
        "matrix": np.asarray(fit["matrix"], dtype=float),
        "eigenvalues": eigenvalues,
        "determinant": float(fit["determinant"]),
        "log_determinant": float(fit["log_determinant"]),
        "relative_rmse": float(fit["relative_rmse"]),
        "leave_one_out_relative_rmse": loo,
        "psd_projection_relative_change": float(fit["psd_projection_relative_change"]),
        "design_rank": int(fit["design_rank"]),
        "num_directions": int(fit["num_directions"]),
        "maximum_tie_fraction": maximum_tie,
        "radius_relative_spread": radius_relative_spread,
        "sign_asymmetry": sign_asymmetry,
        "resolved": resolved,
    }


@dataclass
class ControlledPoint:
    seed_index: int
    bank_seed: int
    beta_target: float
    beta_hat: float
    beta_hat_gate: float
    beta_error: float
    fisher_stability: float
    fisher_information: float
    lambda_ratio: float
    lambda_ratio_raw: float
    effective_rank: float
    horizon_h_n: float
    log_horizon: float
    base_final_loss: float
    base_task_score: float
    base_task_learned: bool
    beta_stationary: bool
    beta_stationarity_rel_span: float
    fisher_information_reference: float = float("nan")
    scalar_fisher_intercept: float = float("nan")
    scalar_fisher_relative_rmse: float = float("nan")
    scalar_fisher_noise_fraction: float = float("nan")
    scalar_fisher_num_scales: int = 0
    scalar_fisher_resolved: bool = False
    control_fim_determinant: float = float("nan")
    control_fim_log_determinant: float = float("nan")
    control_fim_min_eigenvalue: float = float("nan")
    control_fim_max_eigenvalue: float = float("nan")
    control_fim_relative_rmse: float = float("nan")
    control_fim_loo_relative_rmse: float = float("nan")
    control_fim_psd_projection: float = float("nan")
    control_fim_radius_relative_spread: float = float("nan")
    control_fim_sign_asymmetry: float = float("nan")
    control_fim_resolved: bool = False
    lyapunov_exponent: float = float("nan")
    lyapunov_standard_error: float = float("nan")
    lyapunov_convergence_change: float = float("nan")
    lyapunov_converged: bool = False
    task_beta_mean: float = float("nan")
    task_beta_std: float = float("nan")
    beta_drift: float = float("nan")
    tau_gelr: list[float] = field(default_factory=list)
    beta_trace: list[float] = field(default_factory=list)
    horizon_by_budget: dict = field(default_factory=dict)
    horizon_curve: list[dict] = field(default_factory=list)
    control_fim_matrix: list[list[float]] = field(default_factory=list)
    fim_rows: list[dict] = field(default_factory=list)
    fim_branch_spectra: list[np.ndarray] = field(default_factory=list)
    lyapunov_trajectory_exponents: list[float] = field(default_factory=list)
    lyapunov_convergence_steps: list[int] = field(default_factory=list)
    lyapunov_convergence_means: list[float] = field(default_factory=list)


def _run_point(
    cfg: dict,
    beta_target: float,
    quantiles: list[float],
    seed: int,
    *,
    seed_index: int,
    run_horizon: bool,
    measure_fim: bool,
) -> ControlledPoint:
    torch = _torch()
    device = _select_device(str(cfg["device"]))
    if device.type == "cpu":
        torch.set_num_threads(int(cfg["num_threads"]))

    _, _, biases = gate_biases_from_quantiles(
        beta=beta_target,
        quantiles=quantiles,
        tau_min=float(cfg["tau_min"]),
        tau_max=float(cfg["tau_max"]),
    )
    anchor = torch.tensor(biases, dtype=torch.float32, device=device)

    def build(s: int):
        return _build_controlled_rnn(
            input_dim=int(cfg["input_dim"]),
            hidden_size=int(cfg["hidden_size"]),
            gate_biases=biases,
            recurrent_scale=float(cfg["recurrent_scale"]),
            gate_input_scale=float(cfg["gate_input_scale"]),
            gate_recurrent_scale=float(cfg["gate_recurrent_scale"]),
            gate_mode=str(cfg["gate_mode"]),
            device=device,
            seed=s,
        )

    model = build(seed)
    lr = float(cfg["learning_rate"])
    wd = float(cfg["weight_decay"])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)

    beta_trace: list[float] = []
    monitor_every = max(1, int(cfg["base_train_steps"]) // max(6, 3 * int(cfg["stationary_window"])))

    def monitor(step: int) -> None:
        if step % monitor_every != 0 and step + 1 != int(cfg["base_train_steps"]):
            return
        try:
            b, _ = _gelr_beta(
                model, optimizer, lr, cfg, measure_optimizer=False
            )
        except Exception:
            return
        if b == b and 0.0 < b < 50.0:
            beta_trace.append(float(b))

    _, base_final = _train_task(
        model=model,
        optimizer=optimizer,
        cfg=cfg,
        delay=int(cfg["base_delay"]),
        sample_budget=None,
        device=device,
        seed=seed,
        anchor_biases=anchor if str(cfg["gate_mode"]) == "anchored" else None,
        monitor=monitor,
    )
    beta_hat, info = _gelr_beta(model, optimizer, lr, cfg)
    base_task_score = _heldout_r2(
        model, cfg, int(cfg["base_delay"]), device, seed + 81_337
    )
    if not beta_trace or abs(beta_trace[-1] - beta_hat) > 1e-10:
        beta_trace.append(beta_hat)
    window = int(cfg["stationary_window"])
    if len(beta_trace) >= window:
        recent = np.asarray(beta_trace[-window:], dtype=float)
        rel_span = float((recent.max() - recent.min()) / (abs(recent.mean()) + 1e-12))
        stationary = bool(rel_span <= float(cfg["stationary_rel_tol"]))
    else:
        rel_span = float("nan")
        stationary = False

    with torch.no_grad():
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed + 30_000)
        x_probe = torch.randn(1, max(int(cfg["sequence_length"]), 512), int(cfg["input_dim"]), generator=gen).to(device)
        states = model.hidden_states(x_probe)[0].detach().cpu().numpy()
    rank = effective_rank(states, washout=min(64, states.shape[0] // 8))

    lags = _geomspace_int(cfg["lag_min"], min(int(cfg["lag_max"]), int(cfg["sequence_length"]) - 1), cfg["num_lags"])
    budgets = [int(cfg["sample_budget_n"])]
    if int(cfg.get("sample_budget_n2", 0)) > budgets[0]:
        budgets.append(int(cfg["sample_budget_n2"]))
    horizon_by_budget: dict[int, float] = {}
    horizon_curve: list[dict] = []
    task_betas: list[float] = []
    h_primary = float("nan")
    for bi, n_budget in enumerate(budgets if run_horizon else []):
        per_lag = []
        for lag in lags:
            m = build(seed + 7_000 * (bi + 1) + 31 * lag)
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
            _train_task(
                model=m,
                optimizer=opt,
                cfg=cfg,
                delay=lag,
                sample_budget=n_budget,
                device=device,
                seed=seed + 11_000 * (bi + 1) + 37 * lag,
                anchor_biases=anchor if str(cfg["gate_mode"]) == "anchored" else None,
            )
            r2 = _heldout_r2(m, cfg, lag, device, seed + 99_000 + 17 * lag)
            b_task, _ = _gelr_beta(
                m, opt, lr, cfg, measure_optimizer=False
            )
            if 0.0 < b_task < 50.0:
                task_betas.append(b_task)
            per_lag.append((lag, r2))
            horizon_curve.append({
                "beta_target": float(beta_target),
                "sample_budget": int(n_budget),
                "lag": int(lag),
                "r2": float(r2),
            })
        h = _horizon_from_curve(per_lag, float(cfg["horizon_threshold"]))
        horizon_by_budget[n_budget] = math.log(h) if h > 0 else float("nan")
        if bi == 0:
            h_primary = h

    if task_betas:
        tb = np.asarray(task_betas, dtype=float)
        task_beta_mean = float(tb.mean())
        task_beta_std = float(tb.std())
        beta_drift = float(abs(task_beta_mean - beta_hat))
    else:
        task_beta_mean = task_beta_std = beta_drift = float("nan")

    lyapunov = {
        "exponent": float("nan"),
        "standard_error": float("nan"),
        "convergence_change": float("nan"),
        "converged": False,
        "trajectory_exponents": np.asarray([], dtype=float),
        "convergence_steps": np.asarray([], dtype=int),
        "convergence_means": np.asarray([], dtype=float),
    }
    if bool(cfg.get("lyapunov_enabled", True)):
        lyapunov = conditional_diag_gate_lyapunov(
            model, cfg, seed=seed + 4_001_009
        )

    fim = None
    if measure_fim and bool(cfg.get("fim_enabled", True)):
        fim = _estimate_control_chart_fim(
            cfg=cfg,
            quantiles=quantiles,
            beta_target=float(beta_target),
            base_tau=np.asarray(info["tau_gelr"], dtype=float),
            device=device,
            seed=int(seed),
        )
    fim_eigenvalues = (
        np.asarray(fim["eigenvalues"], dtype=float)
        if fim is not None else np.asarray([], dtype=float)
    )
    return ControlledPoint(
        seed_index=int(seed_index),
        bank_seed=int(seed),
        beta_target=float(beta_target),
        beta_hat=float(beta_hat),
        beta_hat_gate=float(info["beta_hat_gate"]),
        beta_error=float(abs(beta_hat - beta_target)),
        # Assigned only after the complete matched bank is available.
        fisher_stability=float("nan"),
        fisher_information=float("nan"),
        lambda_ratio=float(info["lambda_ratio"]),
        lambda_ratio_raw=float(info["lambda_ratio_raw"]),
        effective_rank=float(rank),
        horizon_h_n=float(h_primary),
        log_horizon=float(horizon_by_budget.get(budgets[0], float("nan"))),
        base_final_loss=float(base_final),
        base_task_score=float(base_task_score),
        base_task_learned=bool(base_final < 0.5 and base_task_score >= 0.05),
        beta_stationary=stationary,
        beta_stationarity_rel_span=rel_span,
        fisher_information_reference=float(
            truncated_pareto_fisher(
                beta_hat, float(cfg["tau_min"]), float(cfg["tau_max"])
            )
        ),
        control_fim_determinant=(float(fim["determinant"]) if fim is not None else float("nan")),
        control_fim_log_determinant=(float(fim["log_determinant"]) if fim is not None else float("nan")),
        control_fim_min_eigenvalue=(float(np.min(fim_eigenvalues)) if fim_eigenvalues.size else float("nan")),
        control_fim_max_eigenvalue=(float(np.max(fim_eigenvalues)) if fim_eigenvalues.size else float("nan")),
        control_fim_relative_rmse=(float(fim["relative_rmse"]) if fim is not None else float("nan")),
        control_fim_loo_relative_rmse=(float(fim["leave_one_out_relative_rmse"]) if fim is not None else float("nan")),
        control_fim_psd_projection=(float(fim["psd_projection_relative_change"]) if fim is not None else float("nan")),
        control_fim_radius_relative_spread=(float(fim["radius_relative_spread"]) if fim is not None else float("nan")),
        control_fim_sign_asymmetry=(float(fim["sign_asymmetry"]) if fim is not None else float("nan")),
        control_fim_resolved=bool(fim is not None and fim["resolved"]),
        lyapunov_exponent=float(lyapunov["exponent"]),
        lyapunov_standard_error=float(lyapunov["standard_error"]),
        lyapunov_convergence_change=float(lyapunov["convergence_change"]),
        lyapunov_converged=bool(lyapunov["converged"]),
        task_beta_mean=task_beta_mean,
        task_beta_std=task_beta_std,
        beta_drift=beta_drift,
        tau_gelr=[float(t) for t in info["tau_gelr"]],
        beta_trace=[float(b) for b in beta_trace],
        horizon_by_budget={int(k): float(v) for k, v in horizon_by_budget.items()},
        horizon_curve=horizon_curve,
        control_fim_matrix=(
            np.asarray(fim["matrix"], dtype=float).tolist() if fim is not None else []
        ),
        fim_rows=(list(fim["rows"]) if fim is not None else []),
        fim_branch_spectra=(list(fim["branch_spectra"]) if fim is not None else []),
        lyapunov_trajectory_exponents=[float(value) for value in lyapunov["trajectory_exponents"]],
        lyapunov_convergence_steps=[int(value) for value in lyapunov["convergence_steps"]],
        lyapunov_convergence_means=[float(value) for value in lyapunov["convergence_means"]],
    )


def _assign_scalar_fisher(points: list[ControlledPoint], cfg: dict) -> None:
    """Estimate scalar spectral Fisher curvature within each matched seed bank."""
    by_seed: dict[int, list[ControlledPoint]] = {}
    for point in points:
        by_seed.setdefault(point.seed_index, []).append(point)
    log_bounds = (math.log(float(cfg["tau_min"])), math.log(float(cfg["tau_max"])))
    minimum_scales = int(cfg["scalar_fisher_min_scales"])
    maximum_neighbors = int(cfg["scalar_fisher_max_neighbors"])
    maximum_delta = float(cfg["scalar_fisher_max_delta_beta"])
    for bank in by_seed.values():
        bank.sort(key=lambda point: point.beta_hat)
        for point in bank:
            neighbors = sorted(
                (
                    candidate for candidate in bank
                    if candidate is not point
                    and 0.0 < abs(candidate.beta_hat - point.beta_hat) <= maximum_delta
                ),
                key=lambda candidate: abs(candidate.beta_hat - point.beta_hat),
            )[:maximum_neighbors]
            delta_betas = []
            divergences = []
            for neighbor in neighbors:
                try:
                    divergence = symmetric_kl_spectra(
                        np.asarray(point.tau_gelr, dtype=float),
                        np.asarray(neighbor.tau_gelr, dtype=float),
                        log_bounds=log_bounds,
                        method=str(cfg["scalar_fisher_method"]),
                    )
                except ValueError:
                    continue
                delta_betas.append(float(neighbor.beta_hat - point.beta_hat))
                divergences.append(float(divergence))
            fit = quadratic_fisher_fit(
                np.asarray(delta_betas, dtype=float),
                np.asarray(divergences, dtype=float),
                min_scales=minimum_scales,
            )
            point.scalar_fisher_intercept = float(fit["intercept"])
            point.scalar_fisher_relative_rmse = float(fit["relative_rmse"])
            point.scalar_fisher_noise_fraction = float(fit["noise_fraction"])
            point.scalar_fisher_num_scales = int(fit["num_scales"])
            point.scalar_fisher_resolved = bool(
                fit["resolved"]
                and float(fit["relative_rmse"]) <= float(cfg["scalar_fisher_max_relative_rmse"])
                and float(fit["noise_fraction"]) <= float(cfg["scalar_fisher_max_noise_fraction"])
            )
            if point.scalar_fisher_resolved:
                point.fisher_information = float(fit["fisher"])
                point.fisher_stability = float(1.0 / fit["fisher"])


def _placement_valid(p: ControlledPoint, cfg: dict) -> bool:
    return bool(
        p.beta_hat > 0.0
        and p.base_task_learned
        and p.beta_stationary
        and p.effective_rank >= float(cfg["min_effective_rank"])
        and p.beta_error <= float(cfg["beta_error_tol"])
    )


def _valid(p: ControlledPoint, cfg: dict) -> bool:
    lag_ceiling = min(int(cfg["lag_max"]), int(cfg["sequence_length"]) - 1)
    return bool(
        _placement_valid(p, cfg)
        and p.beta_hat < float(cfg["front_beta_upper"])
        and p.scalar_fisher_resolved
        and p.horizon_h_n > float(cfg["lag_min"])
        and p.horizon_h_n < 0.98 * float(lag_ceiling)
    )


def _loglog_slope(xs: list[float], ys: list[float]) -> float | None:
    x = np.log(np.asarray(xs, dtype=float))
    y = np.log(np.asarray(ys, dtype=float))
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        return None
    return float(np.polyfit(x[m], y[m], 1)[0])


def _horizon_evidence_diagnostics(
    *,
    valid: list[ControlledPoint],
    cfg: dict,
    inv_beta_slope: float | None,
    predicted_inv_beta_slope: float,
    front_slope: float | None,
    empirical_gamma: float | None,
) -> dict:
    """Global claim-level diagnostic: are horizons actually beta-limited?"""
    lag_floor = float(cfg["lag_min"])
    lag_ceiling = float(min(int(cfg["lag_max"]), int(cfg["sequence_length"]) - 1))
    finite_logs = [p.log_horizon for p in valid if p.log_horizon == p.log_horizon]
    if finite_logs:
        log_range = float(max(finite_logs) - min(finite_logs))
        horizon_ratio = float(math.exp(log_range))
    else:
        log_range = horizon_ratio = float("nan")
    floor_count = sum(p.horizon_h_n <= 1.02 * lag_floor for p in valid)
    ceiling_count = sum(p.horizon_h_n >= 0.98 * lag_ceiling for p in valid)
    slope_fraction = (
        float(inv_beta_slope / predicted_inv_beta_slope)
        if inv_beta_slope is not None and predicted_inv_beta_slope > 0
        else None
    )
    expected_front = (
        -1.0 / float(empirical_gamma)
        if empirical_gamma is not None and empirical_gamma > 0.0 else None
    )
    front_fraction = (
        float(front_slope / expected_front)
        if front_slope is not None and expected_front not in (None, 0.0)
        else None
    )
    enough_points = len(valid) >= 4
    beta_ordered = bool(
        enough_points
        and inv_beta_slope is not None
        and inv_beta_slope > 0.0
        and slope_fraction is not None
        and slope_fraction >= 0.25
        and log_range == log_range
        and log_range >= math.log(1.5)
        and floor_count == 0
        and ceiling_count == 0
    )
    front_ordered = bool(
        front_slope is not None
        and front_slope < 0.0
        and front_fraction is not None
        and front_fraction >= 0.25
    )
    reasons = []
    if not enough_points:
        reasons.append("fewer than four valid front points")
    if inv_beta_slope is None or inv_beta_slope <= 0.0:
        reasons.append("log horizon does not increase with 1/beta")
    elif slope_fraction is not None and slope_fraction < 0.25:
        reasons.append("1/beta horizon slope is too small relative to the prediction")
    if log_range != log_range or log_range < math.log(1.5):
        reasons.append("horizon dynamic range is too small")
    if floor_count:
        reasons.append("one or more horizons sit on the lag floor")
    if ceiling_count:
        reasons.append("one or more horizons sit on the lag ceiling")
    if not front_ordered:
        reasons.append("reach-stability front slope is not convincingly negative")
    return {
        "horizon_beta_ordered": beta_ordered,
        "front_slope_ordered": front_ordered,
        "claim_supported": bool(beta_ordered and front_ordered),
        "claim_status": "supported" if beta_ordered and front_ordered else "diagnostic_only",
        "claim_status_reasons": reasons,
        "horizon_log_range": log_range,
        "horizon_ratio": horizon_ratio,
        "horizon_floor_count": floor_count,
        "horizon_ceiling_count": ceiling_count,
        "inv_beta_slope_fraction_of_prediction": slope_fraction,
        "front_slope_fraction_of_prediction": front_fraction,
        "predicted_reach_fisher_front_slope": expected_front,
    }


def _finite_mean(values: list[float]) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite)) if finite.size else float("nan")


def _aggregate_targets(points: list[ControlledPoint], cfg: dict) -> list[dict]:
    grouped: dict[float, list[ControlledPoint]] = {}
    for point in points:
        grouped.setdefault(point.beta_target, []).append(point)
    rows = []
    for target, group in sorted(grouped.items()):
        placement_fraction = float(np.mean([_placement_valid(point, cfg) for point in group]))
        front_fraction = float(np.mean([_valid(point, cfg) for point in group]))
        rows.append({
            "beta_target": float(target),
            "num_replicas": len(group),
            "placement_valid_fraction": placement_fraction,
            "front_valid_fraction": front_fraction,
            "common_feasible": int(
                placement_fraction >= float(cfg["minimum_valid_replica_fraction"])
                and front_fraction >= float(cfg["minimum_valid_replica_fraction"])
            ),
            "beta_hat": _finite_mean([point.beta_hat for point in group]),
            "fisher_information": _finite_mean([
                point.fisher_information for point in group if point.scalar_fisher_resolved
            ]),
            "fisher_stability": _finite_mean([
                point.fisher_stability for point in group if point.scalar_fisher_resolved
            ]),
            "fisher_information_reference": _finite_mean([
                point.fisher_information_reference for point in group
            ]),
            "fisher_stability_reference": float(1.0 / _finite_mean([
                point.fisher_information_reference for point in group
            ])),
            "reach": _finite_mean([point.log_horizon for point in group]),
            "horizon_h_n": _finite_mean([point.horizon_h_n for point in group]),
            "task_score": _finite_mean([point.base_task_score for point in group]),
            "control_fim_log_determinant": _finite_mean([
                point.control_fim_log_determinant
                for point in group if point.control_fim_resolved
            ]),
            "control_fim_resolved_fraction": float(np.mean([
                point.control_fim_resolved for point in group
            ])),
            "lyapunov_exponent": _finite_mean([
                point.lyapunov_exponent for point in group if point.lyapunov_converged
            ]),
        })
    return rows


def _bootstrap_mean_interval(values: list[float], cfg: dict, seed: int) -> list[float] | None:
    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    if sample.size < 2:
        return None
    rng = np.random.default_rng(int(seed))
    draws = np.mean(
        rng.choice(sample, size=(int(cfg["inference_bootstrap"]), sample.size), replace=True),
        axis=1,
    )
    alpha = 1.0 - float(cfg["inference_confidence"])
    return [float(np.quantile(draws, alpha)), float(np.quantile(draws, 1.0 - alpha))]


def _evaluate_navigation_requirements(
    aggregates: list[dict], points: list[ControlledPoint], cfg: dict
) -> list[dict]:
    requirements = list(cfg.get("navigation_requirements", []))
    common = [row for row in aggregates if int(row["common_feasible"]) == 1]
    best_row = max(common, key=lambda row: row["task_score"], default=None)
    best_task = best_row["task_score"] if best_row else float("nan")
    task_margin = float(cfg["task_noninferiority_margin"])
    rows = []
    for index, requirement in enumerate(requirements):
        minimum_reach = float(requirement["minimum_reach"])
        minimum_stability = float(requirement["minimum_fisher_stability"])
        candidates = [
            row for row in common
            if row["reach"] >= minimum_reach
            and row["fisher_stability"] >= minimum_stability
        ]
        selected = min(
            candidates,
            key=lambda row: (
                ((row["reach"] - minimum_reach) / max(abs(minimum_reach), 1e-12)) ** 2
                + (
                    (row["fisher_stability"] - minimum_stability)
                    / max(abs(minimum_stability), 1e-12)
                ) ** 2
            ),
            default=None,
        )
        task_differences = []
        if selected is not None and best_row is not None:
            selected_scores = {
                point.seed_index: point.base_task_score for point in points
                if point.beta_target == selected["beta_target"]
                and _valid(point, cfg)
            }
            best_scores = {
                point.seed_index: point.base_task_score for point in points
                if point.beta_target == best_row["beta_target"]
                and _valid(point, cfg)
            }
            for seed_index in sorted(set(selected_scores) & set(best_scores)):
                task_differences.append(
                    float(selected_scores[seed_index] - best_scores[seed_index])
                )
        task_ci = _bootstrap_mean_interval(
            task_differences, cfg, int(cfg["seed"]) + 91_003 + index
        )
        task_complete = bool(len(task_differences) == int(cfg["num_replicas"]))
        task_noninferior = bool(
            task_complete and task_ci is not None and task_ci[0] > -task_margin
        )
        expected = bool(requirement["expected_feasible"])
        classification_resolved = bool(
            selected is None or (task_complete and task_ci is not None)
        )
        observed = (
            bool(task_noninferior) if selected is not None and classification_resolved
            else False if selected is None
            else None
        )
        rows.append({
            "requirement_index": index,
            "name": str(requirement["name"]),
            "requirement_class": str(requirement["class"]),
            "minimum_reach": minimum_reach,
            "minimum_fisher_stability": minimum_stability,
            "expected_feasible": int(expected),
            "observed_feasible": int(observed) if observed is not None else "",
            "classification_resolved": int(classification_resolved),
            "classification_correct": int(
                classification_resolved and expected == observed
            ),
            "selected_beta_target": selected["beta_target"] if selected else "",
            "selected_beta_hat": selected["beta_hat"] if selected else "",
            "selected_reach": selected["reach"] if selected else "",
            "selected_fisher_stability": selected["fisher_stability"] if selected else "",
            "selected_task_score": selected["task_score"] if selected else "",
            "best_task_beta_target": best_row["beta_target"] if best_row else "",
            "best_task_score": best_task,
            "task_difference_mean": _finite_mean(task_differences),
            "task_difference_lower": task_ci[0] if task_ci else "",
            "task_difference_upper": task_ci[1] if task_ci else "",
            "task_complete_seed_count": len(task_differences),
            "task_noninferiority_resolved": int(task_ci is not None and task_complete),
            "task_noninferior": int(task_noninferior),
            "task_noninferiority_margin": task_margin,
        })
    return rows


def _seed_level_front_inference(points: list[ControlledPoint], cfg: dict) -> dict:
    front_targets = sorted({
        point.beta_target for point in points
        if point.beta_target <= float(cfg["beta_max"]) + 1e-12
    })
    inv_beta_slopes = []
    front_slopes = []
    complete_seed_count = 0
    for seed_index in range(int(cfg["num_replicas"])):
        bank = []
        for target in front_targets:
            matches = [
                point for point in points
                if point.seed_index == seed_index
                and math.isclose(point.beta_target, target, rel_tol=0.0, abs_tol=1e-10)
                and _valid(point, cfg)
            ]
            if len(matches) != 1:
                bank = []
                break
            bank.append(matches[0])
        bank.sort(key=lambda point: point.beta_hat)
        if len(bank) != len(front_targets) or len(bank) < 4:
            continue
        complete_seed_count += 1
        inv_beta_slopes.append(horizon_inv_beta_slope(
            [point.beta_hat for point in bank],
            [point.log_horizon for point in bank],
        ))
        slope = _loglog_slope(
            [point.fisher_stability for point in bank],
            [point.horizon_h_n for point in bank],
        )
        if slope is not None:
            front_slopes.append(float(slope))
    inv_ci = _bootstrap_mean_interval(inv_beta_slopes, cfg, int(cfg["seed"]) + 301_001)
    front_ci = _bootstrap_mean_interval(front_slopes, cfg, int(cfg["seed"]) + 301_009)
    complete = bool(complete_seed_count == int(cfg["num_replicas"]))
    return {
        "complete_seed_count": complete_seed_count,
        "planned_seed_count": int(cfg["num_replicas"]),
        "planned_target_count": len(front_targets),
        "fixed_denominator_complete": complete,
        "inv_beta_slopes": inv_beta_slopes,
        "inv_beta_slope_interval": inv_ci,
        "front_slopes": front_slopes,
        "front_slope_interval": front_ci,
        "resolved": bool(complete and inv_ci is not None and front_ci is not None),
        "orientation_supported": bool(
            complete and inv_ci is not None and front_ci is not None
            and inv_ci[0] > 0.0 and front_ci[1] < 0.0
        ),
    }


def _fim_boundary_inference(points: list[ControlledPoint], cfg: dict) -> dict:
    """Test the Fisher lower boundary using paired, whole-seed resampling."""
    targets = _linspace(
        float(cfg["beta_min"]), float(cfg["beta_max"]), int(cfg["num_beta"])
    )[:max(0, int(cfg.get("fim_num_targets", 0)))]
    planned_seed_count = int(cfg["num_replicas"])
    complete_banks: list[list[ControlledPoint]] = []
    for seed_index in range(planned_seed_count):
        bank = []
        for target in targets:
            matches = [
                point for point in points
                if point.seed_index == seed_index
                and math.isclose(point.beta_target, target, rel_tol=0.0, abs_tol=1e-10)
            ]
            if (
                len(matches) != 1
                or not matches[0].control_fim_resolved
                or not _placement_valid(matches[0], cfg)
                or not math.isfinite(matches[0].control_fim_log_determinant)
            ):
                bank = []
                break
            bank.append(matches[0])
        if bank:
            complete_banks.append(bank)

    base = {
        "attempted_target_count": len(targets),
        "attempted_beta_targets": targets,
        "complete_seed_count": len(complete_banks),
        "planned_seed_count": planned_seed_count,
        "fixed_denominator_complete": bool(
            len(complete_banks) == planned_seed_count and planned_seed_count >= 2
        ),
        "minimum_boundary_selection_probability": float(
            cfg["fim_min_boundary_selection_probability"]
        ),
    }
    if len(targets) < 3 or len(complete_banks) != planned_seed_count or planned_seed_count < 2:
        return {
            **base,
            "resolved": False,
            "orientation_supported": False,
            "slope_mean": None,
            "slope_interval": None,
            "boundary_selection_probability": None,
            "selected_beta_target": None,
            "selected_beta_hat": None,
        }

    beta_matrix = np.asarray([
        [point.beta_hat for point in bank] for bank in complete_banks
    ], dtype=float)
    logdet_matrix = np.asarray([
        [point.control_fim_log_determinant for point in bank]
        for bank in complete_banks
    ], dtype=float)
    mean_beta = np.mean(beta_matrix, axis=0)
    order = np.argsort(mean_beta)
    beta_matrix = beta_matrix[:, order]
    mean_beta = mean_beta[order]
    logdet_matrix = logdet_matrix[:, order]
    ordered_targets = np.asarray(targets, dtype=float)[order]
    observed_logdet = np.mean(logdet_matrix, axis=0)
    slope_mean = float(np.polyfit(mean_beta, observed_logdet, 1)[0])

    rng = np.random.default_rng(int(cfg["seed"]) + 401_003)
    slopes = []
    boundary_selected = []
    for _ in range(int(cfg["inference_bootstrap"])):
        indices = rng.integers(0, planned_seed_count, size=planned_seed_count)
        sampled_beta = np.mean(beta_matrix[indices], axis=0)
        sampled_logdet = np.mean(logdet_matrix[indices], axis=0)
        slopes.append(float(np.polyfit(sampled_beta, sampled_logdet, 1)[0]))
        boundary_selected.append(bool(
            sampled_logdet[0] > float(np.max(sampled_logdet[1:]))
        ))
    alpha = 1.0 - float(cfg["inference_confidence"])
    slope_interval = [
        float(np.quantile(slopes, alpha)),
        float(np.quantile(slopes, 1.0 - alpha)),
    ]
    selection_probability = float(np.mean(boundary_selected))
    selected_index = int(np.argmax(observed_logdet))
    supported = bool(
        slope_interval[1] < 0.0
        and selection_probability
        >= float(cfg["fim_min_boundary_selection_probability"])
    )
    return {
        **base,
        "resolved": True,
        "orientation_supported": supported,
        "slope_mean": slope_mean,
        "slope_interval": slope_interval,
        "boundary_selection_probability": selection_probability,
        "selected_beta_target": float(ordered_targets[selected_index]),
        "selected_beta_hat": float(mean_beta[selected_index]),
    }


def _lyapunov_boundary_inference(points: list[ControlledPoint], cfg: dict) -> dict:
    """Fit the beta=1 crossing by resampling paired whole-network seed banks."""
    planned_seed_count = int(cfg["num_replicas"])
    window = float(cfg["lyapunov_crossing_window"])
    margin = float(cfg["lyapunov_equivalence_margin"])
    grouped: dict[float, list[ControlledPoint]] = {}
    for point in points:
        grouped.setdefault(point.beta_target, []).append(point)
    targets = sorted(
        target for target, group in grouped.items()
        if abs(_finite_mean([point.beta_hat for point in group]) - 1.0) <= window
    )
    complete_banks: list[list[ControlledPoint]] = []
    for seed_index in range(planned_seed_count):
        bank = []
        for target in targets:
            matches = [
                point for point in points
                if point.seed_index == seed_index
                and math.isclose(point.beta_target, target, rel_tol=0.0, abs_tol=1e-10)
                and point.lyapunov_converged
                and _placement_valid(point, cfg)
                and math.isfinite(point.lyapunov_exponent)
            ]
            if len(matches) != 1:
                bank = []
                break
            bank.append(matches[0])
        if bank:
            complete_banks.append(bank)

    equivalence_band = [1.0 - margin, 1.0 + margin]
    base = {
        "attempted_target_count": len(targets),
        "attempted_beta_targets": targets,
        "complete_seed_count": len(complete_banks),
        "planned_seed_count": planned_seed_count,
        "fixed_denominator_complete": bool(
            len(complete_banks) == planned_seed_count and planned_seed_count >= 2
        ),
        "equivalence_band": equivalence_band,
    }
    if len(targets) < 3 or len(complete_banks) != planned_seed_count or planned_seed_count < 2:
        return {
            **base,
            "resolved": False,
            "orientation_valid": False,
            "both_sides_placed": False,
            "equivalent": False,
            "slope": None,
            "intercept": None,
            "slope_interval": None,
            "crossing_beta": None,
            "crossing_interval": None,
        }

    beta_matrix = np.asarray([
        [point.beta_hat for point in bank] for bank in complete_banks
    ], dtype=float)
    exponent_matrix = np.asarray([
        [point.lyapunov_exponent for point in bank] for bank in complete_banks
    ], dtype=float)
    mean_beta = np.mean(beta_matrix, axis=0)
    order = np.argsort(mean_beta)
    mean_beta = mean_beta[order]
    exponent_matrix = exponent_matrix[:, order]
    mean_exponent = np.mean(exponent_matrix, axis=0)
    slope, intercept = np.polyfit(mean_beta, mean_exponent, 1)
    crossing_beta = float(-intercept / slope) if abs(slope) > 1e-12 else float("nan")
    both_sides = bool(mean_beta[0] < 1.0 < mean_beta[-1])

    rng = np.random.default_rng(int(cfg["seed"]) + 501_001)
    slopes = []
    crossings = []
    for _ in range(int(cfg["lyapunov_bootstrap"])):
        indices = rng.integers(0, planned_seed_count, size=planned_seed_count)
        sampled_beta = np.mean(beta_matrix[indices], axis=0)[order]
        sampled_exponent = np.mean(exponent_matrix[indices], axis=0)
        sampled_slope, sampled_intercept = np.polyfit(
            sampled_beta, sampled_exponent, 1
        )
        if abs(sampled_slope) <= 1e-12:
            continue
        slopes.append(float(sampled_slope))
        crossings.append(float(-sampled_intercept / sampled_slope))
    if not slopes or not crossings:
        return {
            **base,
            "resolved": False,
            "orientation_valid": False,
            "both_sides_placed": both_sides,
            "equivalent": False,
            "slope": float(slope),
            "intercept": float(intercept),
            "slope_interval": None,
            "crossing_beta": crossing_beta,
            "crossing_interval": None,
        }
    alpha = 1.0 - float(cfg["inference_confidence"])
    slope_interval = [
        float(np.quantile(slopes, alpha)),
        float(np.quantile(slopes, 1.0 - alpha)),
    ]
    crossing_interval = [
        float(np.quantile(crossings, alpha)),
        float(np.quantile(crossings, 1.0 - alpha)),
    ]
    orientation_valid = bool(slope_interval[0] > 0.0)
    equivalent = bool(
        both_sides and orientation_valid
        and crossing_interval[0] > equivalence_band[0]
        and crossing_interval[1] < equivalence_band[1]
    )
    return {
        **base,
        "resolved": True,
        "orientation_valid": orientation_valid,
        "both_sides_placed": both_sides,
        "equivalent": equivalent,
        "slope": float(slope),
        "intercept": float(intercept),
        "slope_interval": slope_interval,
        "crossing_beta": crossing_beta,
        "crossing_interval": crossing_interval,
    }


def _truncated_log_tau_samples(
    beta: float,
    log_width: float,
    size: int,
    rng: np.random.Generator,
    *,
    uniforms: np.ndarray | None = None,
) -> np.ndarray:
    if uniforms is None:
        uniforms = (np.arange(int(size), dtype=float) + rng.random()) / int(size)
    mass = -math.expm1(-float(beta) * float(log_width))
    return -np.log1p(-uniforms * mass) / float(beta)


def _scalar_fisher_positive_control(cfg: dict, seed: int) -> list[dict]:
    """Check the finite-support Fisher ceiling with the primary estimator."""
    beta = float(cfg["scalar_fisher_positive_control_beta"])
    delta = float(cfg["scalar_fisher_positive_control_delta"])
    if beta <= 0.5 * delta:
        raise ValueError("positive-control beta must exceed half its displacement")
    size = int(cfg["scalar_fisher_positive_control_samples"])
    repetitions = int(cfg["scalar_fisher_positive_control_repetitions"])
    rows = []
    for width_index, width in enumerate(cfg["scalar_fisher_positive_control_log_widths"]):
        width = float(width)
        estimates = []
        for repetition in range(repetitions):
            rng = np.random.default_rng(seed + 10_007 * width_index + 101 * repetition)
            uniforms = (np.arange(size, dtype=float) + rng.random()) / size
            lower = _truncated_log_tau_samples(
                beta - 0.5 * delta, width, size, rng, uniforms=uniforms
            )
            upper = _truncated_log_tau_samples(
                beta + 0.5 * delta, width, size, rng, uniforms=uniforms
            )
            divergence = symmetric_kl_spectra(
                np.exp(lower), np.exp(upper),
                log_bounds=(0.0, width), method=str(cfg["scalar_fisher_method"]),
            )
            estimates.append(max(0.0, 2.0 * divergence / (delta * delta)))
        empirical = float(np.median(estimates))
        exact = float(truncated_pareto_fisher(beta, 1.0, math.exp(width)))
        ceiling = float(width * width / 12.0)
        relative_error = float(abs(empirical - exact) / max(exact, 1e-12))
        ceiling_relative_error = float(
            abs(empirical - ceiling) / max(ceiling, 1e-12)
        )
        exact_ceiling_relative_error = float(
            abs(exact - ceiling) / max(ceiling, 1e-12)
        )
        tolerance = float(cfg["scalar_fisher_positive_control_max_relative_error"])
        rows.append({
            "log_support_width": width,
            "beta": beta,
            "delta_beta": delta,
            "estimated_fisher": empirical,
            "exact_truncated_fisher": exact,
            "uniform_limit_ceiling": ceiling,
            "relative_error": relative_error,
            "ceiling_relative_error": ceiling_relative_error,
            "exact_ceiling_relative_error": exact_ceiling_relative_error,
            "passes": int(
                relative_error <= tolerance and ceiling_relative_error <= tolerance
            ),
        })
    return rows


def run(config: dict, output_dir: Path) -> dict:
    cfg = _controlled_cfg(config)
    if bool(cfg.get("confirmatory", False)) and not bool(cfg.get("preregistration_frozen", False)):
        raise ValueError("a confirmatory Experiment 2 run requires a frozen preregistration")
    if bool(cfg.get("confirmatory", False)) and not bool(
        cfg.get("navigation_requirements_frozen", False)
    ):
        raise ValueError("a confirmatory Experiment 2 run requires frozen navigation requirements")
    if bool(cfg.get("confirmatory", False)) and float(
        cfg["minimum_valid_replica_fraction"]
    ) < 1.0:
        raise ValueError("a confirmatory Experiment 2 run requires the full planned seed denominator")
    front_targets = _linspace(
        float(cfg["beta_min"]), float(cfg["beta_max"]), int(cfg["num_beta"])
    )
    beta_targets = sorted({
        round(float(value), 12)
        for value in front_targets + list(cfg.get("endpoint_beta_targets", []))
    })
    fim_targets = set(front_targets[:max(0, int(cfg.get("fim_num_targets", 0)))])
    quantiles = matched_quantiles(int(cfg["hidden_size"]))
    base_seed = int(cfg["seed"])
    points = []
    for seed_index in range(int(cfg["num_replicas"])):
        bank_seed = base_seed + 100_003 * seed_index
        for beta_target in beta_targets:
            points.append(_run_point(
                cfg,
                beta_target,
                quantiles,
                bank_seed,
                seed_index=seed_index,
                run_horizon=bool(beta_target <= float(cfg["beta_max"]) + 1e-12),
                measure_fim=bool(any(abs(beta_target - value) < 1e-10 for value in fim_targets)),
            ))
    _assign_scalar_fisher(points, cfg)
    points.sort(key=lambda point: (point.beta_hat, point.seed_index))
    valid = [p for p in points if _valid(p, cfg)]
    aggregates = _aggregate_targets(points, cfg)
    aggregate_front = [
        row for row in aggregates
        if int(row["common_feasible"]) == 1
        and row["fisher_stability"] > 0.0
        and row["horizon_h_n"] > 0.0
    ]

    betas = [row["beta_hat"] for row in aggregate_front]
    log_h = [row["reach"] for row in aggregate_front]
    ka = kappa_alpha(float(cfg["alpha_jump"]))
    primary_n = int(cfg["sample_budget_n"])
    inv_beta_slope = horizon_inv_beta_slope(betas, log_h) if len(aggregate_front) >= 2 else None
    predicted_inv_beta_slope = math.log(primary_n) / ka
    front_slope = (
        _loglog_slope(
            [row["fisher_stability"] for row in aggregate_front],
            [row["horizon_h_n"] for row in aggregate_front],
        )
        if len(aggregate_front) >= 2 else None
    )

    scalar_points = [
        point for point in points
        if point.scalar_fisher_resolved and point.beta_hat > 0.0
        and point.fisher_information > 0.0
    ]
    empirical_gamma = None
    scalar_beta_span = 0.0
    if len(scalar_points) >= 3:
        scalar_beta_span = float(
            max(point.beta_hat for point in scalar_points)
            - min(point.beta_hat for point in scalar_points)
        )
        if scalar_beta_span >= 0.20:
            candidate_gamma = fit_gamma(
                [point.beta_hat for point in scalar_points],
                [point.fisher_information for point in scalar_points],
            )
            if candidate_gamma > 0.0:
                empirical_gamma = float(candidate_gamma)
    evidence = _horizon_evidence_diagnostics(
        valid=valid,
        cfg=cfg,
        inv_beta_slope=inv_beta_slope,
        predicted_inv_beta_slope=predicted_inv_beta_slope,
        front_slope=front_slope,
        empirical_gamma=empirical_gamma,
    )
    front_inference = _seed_level_front_inference(points, cfg)

    positive_control_rows = _scalar_fisher_positive_control(cfg, base_seed + 6_000_001)
    positive_control_passed = bool(
        positive_control_rows and all(int(row["passes"]) == 1 for row in positive_control_rows)
    )
    navigation_rows = _evaluate_navigation_requirements(aggregates, points, cfg)
    navigation_resolved = bool(
        navigation_rows and all(
            bool(int(row["classification_resolved"])) for row in navigation_rows
        )
    )
    navigation_correct = bool(
        navigation_resolved
        and all(int(row["classification_correct"]) == 1 for row in navigation_rows)
    )

    fim_aggregate = [
        row for row in aggregates
        if row["control_fim_resolved_fraction"] >= float(cfg["minimum_valid_replica_fraction"])
        and math.isfinite(row["control_fim_log_determinant"])
    ]
    fim_aggregate.sort(key=lambda row: row["beta_hat"])
    fim_inference = _fim_boundary_inference(points, cfg)
    fim_slope = fim_inference["slope_mean"]
    fim_selected = (
        max(fim_aggregate, key=lambda row: row["control_fim_log_determinant"])
        if fim_aggregate else None
    )
    fisher_boundary_criteria_passed = bool(fim_inference["orientation_supported"])

    crossing = _lyapunov_boundary_inference(points, cfg)
    both_sides_placed = bool(crossing["both_sides_placed"])
    lyapunov_boundary_criteria_passed = bool(crossing["equivalent"])

    logn_rows = []
    for p in points:
        bs = sorted(p.horizon_by_budget)
        if len(bs) >= 2:
            logn_rows.append({
                "beta_hat": p.beta_hat,
                "beta_target": p.beta_target,
                "seed_index": p.seed_index,
                "valid_front_point": _valid(p, cfg),
                "logN_slope": horizon_logN_slope(bs, [p.horizon_by_budget[b] for b in bs]),
                "predicted_logN_slope": 1.0 / (ka * p.beta_hat) if p.beta_hat > 0 else None,
            })

    rows = [{
        "seed_index": p.seed_index,
        "bank_seed": p.bank_seed,
        "beta_target": p.beta_target,
        "beta_hat": p.beta_hat,
        "beta_hat_gate": p.beta_hat_gate,
        "beta_error": p.beta_error,
        "fisher_stability": p.fisher_stability,
        "fisher_information": p.fisher_information,
        "fisher_information_reference": p.fisher_information_reference,
        "scalar_fisher_intercept": p.scalar_fisher_intercept,
        "scalar_fisher_relative_rmse": p.scalar_fisher_relative_rmse,
        "scalar_fisher_noise_fraction": p.scalar_fisher_noise_fraction,
        "scalar_fisher_num_scales": p.scalar_fisher_num_scales,
        "scalar_fisher_resolved": int(p.scalar_fisher_resolved),
        "lambda_ratio": p.lambda_ratio,
        "lambda_ratio_raw": p.lambda_ratio_raw,
        "effective_rank": p.effective_rank,
        "horizon_h_n": p.horizon_h_n,
        "log_horizon": p.log_horizon,
        "base_final_loss": p.base_final_loss,
        "base_task_score": p.base_task_score,
        "task_type": str(cfg.get("task_type", "linear_copy")),
        "base_task_learned": int(p.base_task_learned),
        "beta_stationary": int(p.beta_stationary),
        "beta_stationarity_rel_span": p.beta_stationarity_rel_span,
        "task_beta_mean": p.task_beta_mean,
        "task_beta_std": p.task_beta_std,
        "beta_drift": p.beta_drift,
        "control_fim_log_determinant": p.control_fim_log_determinant,
        "control_fim_min_eigenvalue": p.control_fim_min_eigenvalue,
        "control_fim_max_eigenvalue": p.control_fim_max_eigenvalue,
        "control_fim_relative_rmse": p.control_fim_relative_rmse,
        "control_fim_loo_relative_rmse": p.control_fim_loo_relative_rmse,
        "control_fim_psd_projection": p.control_fim_psd_projection,
        "control_fim_radius_relative_spread": p.control_fim_radius_relative_spread,
        "control_fim_sign_asymmetry": p.control_fim_sign_asymmetry,
        "control_fim_f11": p.control_fim_matrix[0][0] if p.control_fim_matrix else float("nan"),
        "control_fim_f12": p.control_fim_matrix[0][1] if p.control_fim_matrix else float("nan"),
        "control_fim_f22": p.control_fim_matrix[1][1] if p.control_fim_matrix else float("nan"),
        "control_fim_resolved": int(p.control_fim_resolved),
        "lyapunov_exponent": p.lyapunov_exponent,
        "lyapunov_standard_error": p.lyapunov_standard_error,
        "lyapunov_convergence_change": p.lyapunov_convergence_change,
        "lyapunov_converged": int(p.lyapunov_converged),
        "placement_valid": int(_placement_valid(p, cfg)),
        "valid_front_point": int(_valid(p, cfg)),
    } for p in points]
    write_csv(output_dir / "controlled_front.csv", rows)
    write_csv(output_dir / "controlled_target_aggregates.csv", aggregates)
    write_csv(output_dir / "controlled_navigation_requirements.csv", navigation_rows)
    write_csv(output_dir / "controlled_fisher_positive_control.csv", positive_control_rows)
    curve_rows = []
    for p in points:
        for row in p.horizon_curve:
            curve_rows.append({
                **row,
                "seed_index": p.seed_index,
                "beta_hat": p.beta_hat,
                "valid_front_point": int(_valid(p, cfg)),
            })
    write_csv(output_dir / "controlled_horizon_curve.csv", curve_rows)
    fim_rows = []
    fim_point_rows = []
    lyapunov_rows = []
    for point_index, point in enumerate(points):
        for row in point.fim_rows:
            fim_rows.append({
                "point_index": point_index,
                "seed_index": point.seed_index,
                "beta_target": point.beta_target,
                "beta_hat": point.beta_hat,
                **row,
            })
        if point.fim_rows:
            fim_point_rows.append({
                "point_index": point_index,
                "seed_index": point.seed_index,
                "beta_target": point.beta_target,
                "beta_hat": point.beta_hat,
                "log_determinant": point.control_fim_log_determinant,
                "minimum_eigenvalue": point.control_fim_min_eigenvalue,
                "maximum_eigenvalue": point.control_fim_max_eigenvalue,
                "relative_rmse": point.control_fim_relative_rmse,
                "leave_one_out_relative_rmse": point.control_fim_loo_relative_rmse,
                "psd_projection_relative_change": point.control_fim_psd_projection,
                "radius_relative_spread": point.control_fim_radius_relative_spread,
                "sign_asymmetry": point.control_fim_sign_asymmetry,
                "f11": point.control_fim_matrix[0][0],
                "f12": point.control_fim_matrix[0][1],
                "f22": point.control_fim_matrix[1][1],
                "resolved": int(point.control_fim_resolved),
            })
        lyapunov_rows.append({
            "point_index": point_index,
            "seed_index": point.seed_index,
            "beta_target": point.beta_target,
            "beta_hat": point.beta_hat,
            "lyapunov_exponent": point.lyapunov_exponent,
            "standard_error": point.lyapunov_standard_error,
            "convergence_change": point.lyapunov_convergence_change,
            "converged": int(point.lyapunov_converged),
            "placement_valid": int(_placement_valid(point, cfg)),
        })
    write_csv(output_dir / "controlled_fim_directions.csv", fim_rows)
    write_csv(output_dir / "controlled_fim_points.csv", fim_point_rows)
    write_csv(output_dir / "controlled_lyapunov.csv", lyapunov_rows)
    arrays = {}
    for index, point in enumerate(points):
        arrays[f"tau_gelr_{index}"] = np.asarray(point.tau_gelr)
        arrays[f"beta_trace_{index}"] = np.asarray(point.beta_trace)
        arrays[f"lyapunov_trajectory_exponents_{index}"] = np.asarray(
            point.lyapunov_trajectory_exponents
        )
        arrays[f"lyapunov_convergence_steps_{index}"] = np.asarray(
            point.lyapunov_convergence_steps
        )
        arrays[f"lyapunov_convergence_means_{index}"] = np.asarray(
            point.lyapunov_convergence_means
        )
        if point.control_fim_matrix:
            arrays[f"control_fim_matrix_{index}"] = np.asarray(
                point.control_fim_matrix, dtype=float
            )
        for branch_index, spectrum in enumerate(point.fim_branch_spectra):
            arrays[f"fim_tau_{index}_{branch_index}"] = np.asarray(spectrum)
    save_arrays(
        output_dir / "controlled_spectra.npz",
        **arrays,
    )

    profile_name = str(cfg["profile_name"])
    scientific_role = (
        "pipeline_only" if profile_name == "smoke"
        else "confirmatory" if bool(cfg.get("confirmatory", False))
        else "development_only"
    )
    module_2a_criteria_passed = bool(
        evidence["claim_supported"] and navigation_resolved and navigation_correct
        and positive_control_passed and front_inference["orientation_supported"]
    )
    frozen = bool(cfg.get("preregistration_frozen", False))

    def module_status(criteria_passed: bool) -> str:
        if profile_name == "smoke":
            return "pipeline_only"
        if not frozen:
            return "development_pass" if criteria_passed else "development_unresolved"
        return "supported" if criteria_passed else "unresolved"
    summary = {
        "experiment": "exp2_unified_controlled",
        "scientific_role": scientific_role,
        "confirmatory": bool(cfg.get("confirmatory", False)),
        "preregistration_frozen": bool(cfg.get("preregistration_frozen", False)),
        "num_points": len(points),
        "num_targets": len(beta_targets),
        "num_replicas": int(cfg["num_replicas"]),
        "num_valid_front_points": len(valid),
        "beta_target_range": [beta_targets[0], beta_targets[-1]] if beta_targets else None,
        "front_beta_target_range": [front_targets[0], front_targets[-1]] if front_targets else None,
        "beta_hat_range": [points[0].beta_hat, points[-1].beta_hat] if points else None,
        "valid_beta_hat_range": [valid[0].beta_hat, valid[-1].beta_hat] if valid else None,
        "beta_absolute_error_mean": float(np.mean([p.beta_error for p in points])) if points else None,
        "beta_absolute_error_max": float(np.max([p.beta_error for p in points])) if points else None,
        "base_task_learned_fraction": sum(p.base_task_learned for p in points) / len(points) if points else None,
        "beta_stationary_fraction": sum(p.beta_stationary for p in points) / len(points) if points else None,
        "beta_stationarity_rel_span_max": max(
            (p.beta_stationarity_rel_span for p in points if p.beta_stationarity_rel_span == p.beta_stationarity_rel_span),
            default=None,
        ),
        "beta_drift_max": max((p.beta_drift for p in valid if p.beta_drift == p.beta_drift), default=None),
        "rank_guard_min": min((p.effective_rank for p in points), default=None),
        "lambda_ratio_max": max((p.lambda_ratio for p in points), default=None),
        "lambda_ratio_raw_max": max((p.lambda_ratio_raw for p in points), default=None),
        "lambda_role": "bounded_adamw_rayleigh_amplitude",
        "anchor_coordinate": "base_gate_transport",
        "gelr_support": str(cfg["gelr_support"]),
        "task_type": str(cfg.get("task_type", "linear_copy")),
        "kappa_alpha": ka,
        "primary_sample_budget_N": primary_n,
        "inv_beta_horizon_slope": inv_beta_slope,
        "predicted_inv_beta_horizon_slope": predicted_inv_beta_slope,
        "reach_fisher_front_slope": front_slope,
        **evidence,
        "logN_horizon_slopes": logn_rows,
        "empirical_scalar_fisher_gamma": empirical_gamma,
        "empirical_scalar_fisher_beta_span": scalar_beta_span,
        "scalar_fisher_resolved_fraction": float(np.mean([
            point.scalar_fisher_resolved for point in points
        ])) if points else 0.0,
        "scalar_fisher_positive_control_passed": positive_control_passed,
        "scalar_fisher_estimator": "multi-scale local average-symmetric-KL curvature with fitted noise intercept",
        "scalar_fisher_divergence_convention": "D_sym=0.5*(KL(p||q)+KL(q||p)); 2D_sym=I*(delta beta)^2+o(delta beta^2)",
        "navigation_requirements_resolved": navigation_resolved,
        "navigation_requirements_correct": navigation_correct,
        "navigation_requirement_results": navigation_rows,
        "navigation_requirements_frozen": bool(cfg.get("navigation_requirements_frozen", False)),
        "claim_alpha_allocation": dict(cfg["claim_alpha_allocation"]),
        "module_2a_navigation_criteria_passed": module_2a_criteria_passed,
        "module_2a_navigation_supported": bool(frozen and module_2a_criteria_passed),
        "module_2a_status": module_status(module_2a_criteria_passed),
        "module_2a_seed_level_inference": front_inference,
        "control_fim_chart": {
            "coordinates": ["beta_anchor_target", "log_recurrent_scale"],
            "beta_coordinate_scale": float(cfg["fim_beta_coordinate_scale"]),
            "log_recurrent_coordinate_scale": float(cfg["fim_log_recurrent_coordinate_scale"]),
            "scope": "conditional two-dimensional placement-control chart; not the unrestricted F_omega",
        },
        "control_fim_estimator": "Berisha-Hero D_alpha Friedman-Rafsky divergence with PSD quadratic reconstruction",
        "control_fim_divergence_convention": "q=2D_alpha=u^T F u+o(||u||^2)",
        "control_fim_num_resolved_targets": len(fim_aggregate),
        "control_fim_logdet_beta_slope": fim_slope,
        "control_fim_selected_beta": fim_selected["beta_hat"] if fim_selected else None,
        "control_fim_seed_level_inference": fim_inference,
        "module_2b_fisher_boundary_criteria_passed": fisher_boundary_criteria_passed,
        "module_2b_fisher_boundary_supported": bool(frozen and fisher_boundary_criteria_passed),
        "module_2b_status": module_status(fisher_boundary_criteria_passed),
        "lyapunov_input_convention": "conditional iid standard-normal input; exact trained DiagGate Jacobian",
        "lyapunov_both_sides_placed": both_sides_placed,
        "lyapunov_crossing": crossing,
        "module_2c_lyapunov_boundary_criteria_passed": lyapunov_boundary_criteria_passed,
        "module_2c_lyapunov_boundary_supported": bool(frozen and lyapunov_boundary_criteria_passed),
        "module_2c_status": module_status(lyapunov_boundary_criteria_passed),
        "claim_family_policy": "2A primary; 2B and 2C separately gated secondary families; no cross-module rescue",
        "estimator_references": {
            "control_fim": "Berisha and Hero (2015), IEEE Signal Processing Letters, doi:10.1109/LSP.2014.2378514",
            "criticality_application": "Livi, Bianchi, and Alippi (2018), IEEE TNNLS, doi:10.1109/TNNLS.2016.2644268",
            "finite_difference_resolution": "Har-Shemesh et al. (2016), Physical Review E, doi:10.1103/PhysRevE.93.023301",
        },
        "validity_gate": (
            "placement, task, stationarity, rank, and beta-error certification; "
            "front points additionally require resolved empirical scalar Fisher "
            "curvature and an interior learnability horizon"
        ),
        "note": (
            "Unified Experiment 2 uses one bank of controlled, trainable DiagGate "
            "networks under AdamW. Fisher values are estimated from measured laws, "
            "never assigned as a power of beta. Navigation, control-chart Fisher "
            "criticality, and Lyapunov criticality retain independent gates."
        ),
    }
    write_json(output_dir / "summary.json", summary)
    return {
        "num_points": len(points),
        "num_valid_front_points": len(valid),
        "beta_hat_range": summary["beta_hat_range"],
        "scientific_role": scientific_role,
        "reach_fisher_front_slope": front_slope,
        "predicted_reach_fisher_front_slope": summary["predicted_reach_fisher_front_slope"],
        "module_2a_status": summary["module_2a_status"],
        "module_2b_status": summary["module_2b_status"],
        "module_2c_status": summary["module_2c_status"],
    }
