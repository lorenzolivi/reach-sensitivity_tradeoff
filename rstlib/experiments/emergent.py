"""Emergent-RNN experiment — the free-gate RNN validation.

This is the experiment the manuscript is actually about: trained multi-gate RNNs
under SGD-like (AdamW) optimization in which the spectral exponent **beta is not
prescribed but EMERGES** from the coupled architecture--optimizer dynamics. It is
NOT the forced-spectrum sanity tool (that is quarantined in front_rnn.py); here the
gates are FREE (trainable, no spectral anchor) and beta is read off after training.

Protocol (per swept knob value w -> one emergent operating point):

  1. Train a free-gate multi-gate RNN with AdamW on a long-memory task to
     quasi-stationarity. The swept knob (default: recurrent gain) shifts where the
     architecture--optimizer dynamics settle the gate time-scale spectrum, so a
     RANGE of emergent beta is produced across the sweep.
  2. Measure the EMERGENT beta_hat from the GELR spectrum mu = Lambda * Gamma:
     tau_q comes from the realized dynamic-gate transport, while Lambda_q is the
     neuron-wise Rayleigh projection of AdamW's local preconditioner. Bounded
     Lambda changes the GELR amplitude but not its asymptotic temporal exponent.
     Record the Lambda sandwich ratio and the effective-rank guard.
  3. Fisher stability S_F = beta_hat^gamma (prop:fisher_scaling). Across adjacent
     operating points we additionally measure I_hat(beta) by symmetric-KL between
     neighbouring GELR spectra and fit gamma (rstlib.core.measurement).
  4. Learnability horizon R_N. Per the calibration finding documented in the
     manuscript's experimental-validation section:
     freeze-then-decode on a random or trained core measures rank/interference, NOT
     learnability, so the horizon is measured as a genuine TRAINABILITY experiment --
     for each lag ell, train the SAME-config network end-to-end on the lag-ell copy
     task at a fixed sample budget N and read off the largest learnable ell:
         Hat_H_N = max{ ell : held-out R^2(ell) >= theta },   R_hat_N = log Hat_H_N.

Validation read-outs (all parameter-free given kappa_alpha = alpha/(alpha-1), N):

  reach at fixed N:
      log Hat_H_N ~ 1/beta_hat with slope (log N)/kappa_alpha.
  reach at fixed beta:
      log Hat_H_N ~ log N with slope 1/(kappa_alpha beta_hat).
  front projection:
      (S_F = beta_hat^gamma, R_N = log Hat_H_N) should trace slope -1/gamma.
  endpoint proxies:
      smallest emergent beta_hat -> Fisher-side endpoint proxy
      (I_hat large, S_F small); largest emergent beta_hat -> Lyapunov-side
      proxy. Actual det-F and top-Lyapunov estimators are endpoint diagnostics
      still to add.

Compute note: this trains O(num_knob * num_lags * (num_N + 1)) networks and is the
GPU/M5 workload. The scientific reductions it calls (GELR combine, truncated-Pareto
MLE, KL-Fisher, learnability-horizon extraction + rank guard) are pure NumPy and are
unit-tested without torch; this module is only the training glue around them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rstlib.core.forced_spectrum import beta_estimator
from rstlib.core.io_utils import save_arrays, write_csv, write_json
from rstlib.core.learnability import (
    effective_rank,
    horizon_inv_beta_slope,
    horizon_logN_slope,
    kappa_alpha,
)
from rstlib.core.measurement import (
    fisher_information_kl,
    fit_gamma,
    gelr_effective_rates,
    transport_time_constants,
)


# --------------------------------------------------------------------------- #
# torch glue (lazy: importing this module must not require torch).
# --------------------------------------------------------------------------- #
def _torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The emergent-RNN experiment requires PyTorch. Install torch (M5/GPU) "
            "or run the analytic layer with --modality theory instead."
        ) from exc
    return torch


def _select_device(requested: str = "auto"):
    torch = _torch()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Requested device='cuda', but this PyTorch build does not have CUDA enabled. "
            "Use DEVICE=auto/DEVICE=mps on Apple Silicon, or run on a CUDA-enabled Python environment."
        )
    if requested == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not torch.backends.mps.is_available():
            raise RuntimeError(
                "Requested device='mps', but this PyTorch build does not expose MPS. "
                "Use DEVICE=auto/DEVICE=cpu here, or install a PyTorch build with MPS support."
            )
    return torch.device(requested)


def _chrono_gate_logits(hidden_size: int, tau_init_max: float, seed: int) -> np.ndarray:
    """Chrono-style gate-logit initialisation (Tallec & Ollivier 2018, forget-gate
    bias): draw per-neuron timescales tau log-uniformly on [1, tau_init_max] and set
    g_q = logit(s_q), s_q = 1 - exp(-1/tau_q). This is INITIALISATION only -- it puts
    the network in a regime where long memory is *reachable* (otherwise a sigmoid(0)
    gate has tau~1.4 and cannot carry a delay-6 dependency, so the task never trains
    and the spectrum never leaves its light-tailed init). beta still EMERGES: training
    is free to move every gate, and the swept knob reshapes where they settle."""
    rng = np.random.default_rng(seed)
    tau = np.exp(rng.uniform(math.log(1.0), math.log(max(1.0 + 1e-6, tau_init_max)), hidden_size))
    s = np.clip(1.0 - np.exp(-1.0 / tau), 1e-6, 1.0 - 1e-6)
    return np.log(s / (1.0 - s)).astype("float32")


def _build_free_gate_rnn(input_dim: int, hidden_size: int, recurrent_scale: float,
                         gate_bias_spread: float, device: Any, seed: int,
                         gate_init: str = "chrono", tau_init_max: float = 25.0,
                         gate_input_scale: float = 0.1,
                         gate_recurrent_scale: float = 0.1):
    """Paper-aligned DiagGate RNN with free, input/state-dependent gates.

    The architecture is exactly the manuscript's per-neuron multi-gate form,

    ``s_t = sigmoid(W_s x_t + U_s h_{t-1} + b_s)``
    ``h_t = (1-s_t) h_{t-1} + s_t tanh(W_h x_t + U_h h_{t-1} + b_h)``.

    ``gate_logit`` is retained as the name of ``b_s`` because the online Exp1
    actuator injects controlled drift/diffusion into that base log-rate chart.
    ``W_s`` and ``U_s`` remain fully trainable and unanchored, so the realized
    gate trajectories and transport spectrum are input- and state-dependent.
    Chrono initialization applies only to ``b_s``.
    """
    torch = _torch()
    torch.manual_seed(seed)
    if gate_init == "chrono":
        g0 = torch.tensor(_chrono_gate_logits(hidden_size, tau_init_max, seed))
    elif gate_init == "gaussian":
        gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
        g0 = torch.randn(hidden_size, generator=gen) * gate_bias_spread
    else:
        raise ValueError("gate_init must be 'chrono' or 'gaussian'")

    class _Module(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            scale_in = 1.0 / math.sqrt(max(1, input_dim))
            scale_rec = recurrent_scale / math.sqrt(max(1, hidden_size))
            self.w_in = torch.nn.Parameter(torch.randn(hidden_size, input_dim) * scale_in)
            self.w_rec = torch.nn.Parameter(torch.randn(hidden_size, hidden_size) * scale_rec)
            self.bias = torch.nn.Parameter(torch.zeros(hidden_size))
            gate_in = float(gate_input_scale) / math.sqrt(max(1, input_dim))
            gate_rec = float(gate_recurrent_scale) / math.sqrt(max(1, hidden_size))
            self.w_gate = torch.nn.Parameter(
                torch.randn(hidden_size, input_dim) * gate_in
            )
            self.u_gate = torch.nn.Parameter(
                torch.randn(hidden_size, hidden_size) * gate_rec
            )
            # Broad base-rate initialization; all gate parameters remain free.
            self.gate_logit = torch.nn.Parameter(g0.clone())
            self.readout = torch.nn.Linear(hidden_size, 1)
            self.input_dim = int(input_dim)
            self.hidden_size = int(hidden_size)

        def _roll(self, x, mode: str):
            batch, steps, _ = x.shape
            h = torch.zeros(batch, self.w_rec.shape[0], device=x.device)
            outs, states, gates, proposals, previous_states = [], [], [], [], []
            for t in range(steps):
                h_previous = h
                gate = torch.sigmoid(
                    x[:, t, :] @ self.w_gate.T
                    + h_previous @ self.u_gate.T
                    + self.gate_logit
                )
                proposal = torch.tanh(
                    x[:, t, :] @ self.w_in.T
                    + h_previous @ self.w_rec.T
                    + self.bias
                )
                h = (1.0 - gate) * h_previous + gate * proposal
                if mode == "states":
                    states.append(h)
                elif mode == "outputs":
                    outs.append(self.readout(h))
                elif mode == "diagnostics":
                    states.append(h)
                    gates.append(gate)
                    proposals.append(proposal)
                    previous_states.append(h_previous)
                else:
                    raise ValueError("mode must be outputs, states, or diagnostics")
            if mode == "outputs":
                return torch.stack(outs, dim=1)
            if mode == "states":
                return torch.stack(states, dim=1)
            return {
                "inputs": x,
                "states": torch.stack(states, dim=1),
                "previous_states": torch.stack(previous_states, dim=1),
                "gates": torch.stack(gates, dim=1),
                "proposals": torch.stack(proposals, dim=1),
            }

        def forward(self, x):
            return self._roll(x, mode="outputs")

        def hidden_states(self, x):
            return self._roll(x, mode="states")

        def transport_diagnostics(self, x):
            return self._roll(x, mode="diagnostics")

    return _Module().to(device)


def _memory_feature(x):
    torch = _torch()
    if x.shape[-1] >= 2:
        return torch.tanh(x[:, :, 0] + 0.5 * x[:, :, 1])
    return torch.tanh(x[:, :, 0])


def _integrated_memory_target(x, window: int, *, age_weighted: bool = False):
    """Normalized running memory target over the previous ``window`` inputs.

    For t >= window:
        y_t = sum_{k=1}^{window} phi(x_{t-k}) / sqrt(window)

    The sqrt normalization keeps target variance roughly constant as the horizon
    window grows, so the lag sweep measures temporal structure rather than a
    changing target scale.
    """
    torch = _torch()
    feature = _memory_feature(x)
    if age_weighted:
        windows = feature.unfold(dimension=1, size=window, step=1)[:, :x.shape[1] - window, :]
        weights = torch.arange(window, 0, -1, dtype=feature.dtype, device=x.device)
        return (windows @ weights) / torch.linalg.vector_norm(weights)
    csum = torch.cat([torch.zeros(feature.shape[0], 1, device=x.device), torch.cumsum(feature, dim=1)], dim=1)
    target = (csum[:, window:x.shape[1]] - csum[:, :x.shape[1] - window]) / math.sqrt(float(window))
    return target


def _make_delay_batch(
    batch_size, seq_len, delay, input_dim, device, seed,
    task_type: str = "linear_copy", *, input_scale: float = 1.0,
    input_mean: float = 0.0, input_ar: float = 0.0,
):
    """Delayed and horizon-memory task family.

    ``linear_copy`` is the original pointwise baseline: y_t = x_{t-delay,0}.
    ``delayed_tanh`` and ``delayed_product`` keep the pointwise lag structure but
    require a nonlinear transform. ``integrated_tanh`` is a uniform nonlinear
    integral over the previous ``delay`` steps. ``kernel_memory`` is the current
    controlled horizon task: the same nonlinear memory window, but with a
    deterministic ramp kernel that gives older inputs more weight. That makes
    the lag/window sweep less solvable from short-timescale recent state alone.
    """
    torch = _torch()
    delay = int(delay)
    if delay <= 0:
        raise ValueError("delay must be positive")
    valid_tasks = {"linear_copy", "delayed_tanh", "delayed_product", "kernel_memory", "integrated_tanh"}
    if task_type not in valid_tasks:
        raise ValueError(
            "task_type must be one of: linear_copy, delayed_tanh, delayed_product, "
            "kernel_memory, integrated_tanh"
        )
    gen = torch.Generator(device="cpu")  # CPU generator is portable across devices
    gen.manual_seed(seed)
    if abs(float(input_ar)) >= 1.0:
        raise ValueError("input_ar must have magnitude below one")
    innovations = torch.randn(batch_size, seq_len, input_dim, generator=gen)
    if input_ar:
        x_cpu = torch.empty_like(innovations)
        x_cpu[:, 0, :] = innovations[:, 0, :]
        innovation_scale = math.sqrt(max(1e-12, 1.0 - float(input_ar) ** 2))
        for step in range(1, seq_len):
            x_cpu[:, step, :] = (
                float(input_ar) * x_cpu[:, step - 1, :]
                + innovation_scale * innovations[:, step, :]
            )
    else:
        x_cpu = innovations
    x = (float(input_scale) * x_cpu + float(input_mean)).to(device)
    y = torch.zeros(batch_size, seq_len, 1, device=device)
    if delay < seq_len:
        if task_type == "kernel_memory":
            target = _integrated_memory_target(x, delay, age_weighted=True)
        elif task_type == "integrated_tanh":
            target = _integrated_memory_target(x, delay)
        else:
            delayed = x[:, :-delay, :]
        if task_type == "linear_copy":
            target = delayed[:, :, 0]
        elif task_type == "delayed_tanh":
            target = _memory_feature(delayed)
        elif task_type == "delayed_product":
            if input_dim >= 2:
                target = delayed[:, :, 0] * delayed[:, :, 1]
            else:
                target = delayed[:, :, 0] ** 2 - 1.0
        elif task_type in ("kernel_memory", "integrated_tanh"):
            pass
        y[:, delay:, 0] = target
    return x, y


def _adamw_rate_and_second_moment(
    optimizer, param, fallback_lr: float, fallback_eps: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return AdamW's bias-corrected diagonal rate and second moment.

    The preconditioner in the manuscript is the adaptive gradient multiplier,
    excluding AdamW's decoupled weight-decay term.  Parameter-group learning rates,
    epsilon values, and second-moment bias correction are respected.
    """
    torch = _torch()
    group = next(
        (
            candidate for candidate in optimizer.param_groups
            if any(item is param for item in candidate["params"])
        ),
        None,
    )
    lr = float(group.get("lr", fallback_lr)) if group is not None else float(fallback_lr)
    eps = float(group.get("eps", fallback_eps)) if group is not None else float(fallback_eps)
    state = optimizer.state.get(param, {})
    second = state.get("max_exp_avg_sq") if group and group.get("amsgrad", False) else None
    if second is None:
        second = state.get("exp_avg_sq")
    if second is None:
        shape = tuple(param.shape)
        return np.full(shape, lr, dtype=float), np.zeros(shape, dtype=float), False

    step_value = state.get("step", 0)
    step = float(step_value.detach().cpu()) if hasattr(step_value, "detach") else float(step_value)
    beta2 = float(group.get("betas", (0.9, 0.999))[1]) if group is not None else 0.999
    correction = 1.0 - beta2 ** max(step, 1.0)
    with torch.no_grad():
        second_hat = second / correction
        rate = lr / (torch.sqrt(second_hat) + eps)
    return (
        rate.detach().cpu().numpy().astype(float),
        second_hat.detach().cpu().numpy().astype(float),
        True,
    )


def _projected_adamw_neuron_rates(
    model, optimizer, diagnostics: dict, lr: float, max_samples: int
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rayleigh-project the full AdamW preconditioner onto each hidden unit.

    For DiagGate, the local parameter-state Jacobian row has nonzero entries only
    in the corresponding rows of ``W_h``, ``U_h``, ``W_s``, ``U_s`` and their
    biases.  The analytic derivatives let us evaluate the Rayleigh quotient over
    all diagnostic sample/time positions without materializing an ``H x P``
    Jacobian.  The returned RMS is the analogous projection of AdamW's corrected
    second moment and supplies the active-unit diagnostic.
    """
    rate_arrays: dict[str, np.ndarray] = {}
    moment_arrays: dict[str, np.ndarray] = {}
    state_flags = []
    for name in ("w_in", "w_rec", "bias", "w_gate", "u_gate", "gate_logit"):
        rate, moment, available = _adamw_rate_and_second_moment(
            optimizer, getattr(model, name), lr
        )
        rate_arrays[name] = rate
        moment_arrays[name] = moment
        state_flags.append(available)

    x = diagnostics["inputs"].detach().cpu().numpy().astype(float)
    previous = diagnostics["previous_states"].detach().cpu().numpy().astype(float)
    proposal = diagnostics["proposals"].detach().cpu().numpy().astype(float)
    gate = diagnostics["gates"].detach().cpu().numpy().astype(float)
    x = x.reshape(-1, x.shape[-1])
    previous = previous.reshape(-1, previous.shape[-1])
    proposal = proposal.reshape(-1, proposal.shape[-1])
    gate = gate.reshape(-1, gate.shape[-1])
    if max_samples > 0 and x.shape[0] > max_samples:
        indices = np.linspace(0, x.shape[0] - 1, max_samples, dtype=int)
        x = x[indices]
        previous = previous[indices]
        proposal = proposal[indices]
        gate = gate[indices]

    x_sq = x * x
    previous_sq = previous * previous
    candidate_sq = (gate * (1.0 - proposal * proposal)) ** 2
    gate_sq = ((proposal - previous) * gate * (1.0 - gate)) ** 2
    feature_norm = (
        np.sum(x_sq, axis=1, keepdims=True)
        + np.sum(previous_sq, axis=1, keepdims=True)
        + 1.0
    )
    denominator = np.sum((candidate_sq + gate_sq) * feature_norm, axis=0)

    def weighted_sum(coeff_sq: np.ndarray, arrays: dict[str, np.ndarray], prefix: str) -> np.ndarray:
        input_name, recurrent_name, bias_name = (
            ("w_in", "w_rec", "bias")
            if prefix == "candidate"
            else ("w_gate", "u_gate", "gate_logit")
        )
        weighted = (
            x_sq @ arrays[input_name].T
            + previous_sq @ arrays[recurrent_name].T
            + arrays[bias_name][None, :]
        )
        return np.sum(coeff_sq * weighted, axis=0)

    rate_numerator = (
        weighted_sum(candidate_sq, rate_arrays, "candidate")
        + weighted_sum(gate_sq, rate_arrays, "gate")
    )
    moment_numerator = (
        weighted_sum(candidate_sq, moment_arrays, "candidate")
        + weighted_sum(gate_sq, moment_arrays, "gate")
    )
    positive = denominator > np.finfo(float).tiny
    projected = np.full(model.hidden_size, float(lr), dtype=float)
    projected[positive] = rate_numerator[positive] / denominator[positive]
    projected_moment = np.zeros(model.hidden_size, dtype=float)
    projected_moment[positive] = moment_numerator[positive] / denominator[positive]
    projected_rms = np.sqrt(np.clip(projected_moment, 0.0, None))
    return projected, projected_rms, {
        "optimizer_state_complete": bool(all(state_flags)),
        "sensitivity_denominator": denominator,
        "projection_scope": "pooled_local_parameter_state_jacobian",
        "projection_samples": int(x.shape[0]),
    }


def _diagnostic_gate_trajectories(model, cfg: dict) -> dict:
    """Evaluate the frozen model on one fixed, independent diagnostic batch."""
    torch = _torch()
    batch = int(cfg.get("gelr_probe_batch_size", min(int(cfg.get("batch_size", 16)), 16)))
    steps = int(cfg.get("gelr_probe_sequence_length", cfg.get("sequence_length", 96)))
    seed = int(cfg.get("gelr_probe_seed", int(cfg.get("seed", 0)) + 730_001))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    x = torch.randn(batch, steps, model.input_dim, generator=generator).to(
        model.gate_logit.device
    )
    with torch.no_grad():
        return model.transport_diagnostics(x)


def _support_for(samples: np.ndarray, cfg: dict, *, empirical_ok: bool = True) -> tuple[float, float]:
    if empirical_ok and str(cfg.get("gelr_support", "empirical")) == "empirical":
        xs = np.asarray(samples, dtype=float)
        xs = xs[np.isfinite(xs) & (xs > 0.0)]
        if xs.size >= 2:
            lo = float(np.min(xs))
            hi = float(np.max(xs))
            if hi > lo:
                return lo, hi
    return float(cfg["tau_min"]), float(cfg["tau_max"])


def _estimate_model_beta(
    model,
    optimizer,
    lr: float,
    cfg: dict,
    active_mask: np.ndarray | None = None,
    measure_optimizer: bool = True,
) -> tuple[float, dict]:
    """Estimate beta from the paper's dynamic DiagGate/GELR spectrum.

    The time scale is inferred from the gate-product decay rate on a fixed
    independent diagnostic batch.  AdamW enters through a full local
    parameter-state Rayleigh projection and is retained as the bounded-amplitude
    sandwich diagnostic; it is not used to divide or otherwise rescale ``tau``.
    A supplied ``active_mask`` is used verbatim so matched branches compare the
    same checkpoint-defined neuron population.
    """
    diagnostics = _diagnostic_gate_trajectories(model, cfg)
    gates = diagnostics["gates"].detach().cpu().numpy().astype(float)
    tau_gate_all = transport_time_constants(gates)
    if measure_optimizer:
        lam_all, projected_rms, projection = _projected_adamw_neuron_rates(
            model,
            optimizer,
            diagnostics,
            lr,
            max_samples=int(cfg.get("gelr_rayleigh_samples", 64)),
        )
    else:
        lam_all = np.ones(tau_gate_all.size, dtype=float)
        projected_rms = np.ones(tau_gate_all.size, dtype=float)
        projection = {
            "optimizer_state_complete": False,
            "projection_scope": "not_evaluated_for_monitor_snapshot",
            "projection_samples": 0,
        }
    n_units = int(tau_gate_all.size)
    estimator = str(cfg.get("beta_estimator", "truncated_tail_mle"))
    tail = float(cfg["tail_fraction"])

    def _beta_on(tau_g: np.ndarray, lam_q: np.ndarray) -> tuple[float, dict]:
        g = gelr_effective_rates(tau_g, lam_q)
        tg = np.asarray(g["tau_gelr"], dtype=float)
        lo, hi = _support_for(tg, cfg)
        in_support = np.isfinite(tg) & (tg >= lo) & (tg <= hi)
        finite = np.isfinite(tg) & (tg > 0.0)
        observed = np.clip(tg[finite], lo, hi)
        if observed.size < max(8, int(0.1 * tg.size)):
            raise ValueError(
                "too few finite GELR time scales are available for beta estimation"
            )
        b = beta_estimator(observed.tolist(), tail_fraction=tail, method=estimator,
                           tau_min=lo, tau_max=hi)
        return float(b), {"tau_gelr": observed, "tau_gelr_min": lo,
                          "tau_gelr_max": hi, "support_fraction": float(in_support.mean()),
                          "lambda_ratio": float(g["lambda_ratio"])}

    # RAW: all units, retained as an estimator/optimizer diagnostic.
    beta_hat_raw, raw = _beta_on(tau_gate_all, lam_all)

    # ACTIVE: define once at the checkpoint, then reuse exactly in every branch.
    frac = float(cfg.get("gelr_active_floor", 0.0))
    finite_mask = (
        np.isfinite(tau_gate_all) & (tau_gate_all > 0.0)
        & np.isfinite(lam_all) & (lam_all > 0.0)
    )
    positive_rms = projected_rms[finite_mask & (projected_rms > 0.0)]
    if frac <= 0.0 or positive_rms.size == 0:
        activity_threshold = 0.0
        candidate_mask = finite_mask
    else:
        activity_threshold = frac * float(np.median(positive_rms))
        candidate_mask = finite_mask & (projected_rms >= activity_threshold)
    min_active = max(8, int(0.25 * n_units))
    if active_mask is None:
        active_mask_fallback = int(candidate_mask.sum()) < min_active
        mask = finite_mask if active_mask_fallback else candidate_mask
        mask_source = "checkpoint_projected_optimizer_activity"
    else:
        mask = np.asarray(active_mask, dtype=bool)
        if mask.shape != (n_units,):
            raise ValueError("active_mask must align with the hidden-unit dimension")
        if int(mask.sum()) < min_active:
            raise ValueError("frozen checkpoint mask retains too few active units")
        active_mask_fallback = False
        mask_source = "frozen_checkpoint_mask"
    tau_gate = tau_gate_all[mask]
    beta_hat_active, act = _beta_on(tau_gate, lam_all[mask])

    return float(beta_hat_active), {
        "beta_hat_active": float(beta_hat_active),
        "beta_hat_raw": float(beta_hat_raw),
        # Bounded Lambda does not change the asymptotic transport spectrum.
        "beta_hat_gate": float(beta_hat_active),
        "tau_gate": tau_gate,
        "tau_gelr": act["tau_gelr"],
        "tau_gelr_min": act["tau_gelr_min"],
        "tau_gelr_max": act["tau_gelr_max"],
        "support_fraction": act["support_fraction"],
        "lambda_ratio": act["lambda_ratio"],
        "lambda_ratio_raw": raw["lambda_ratio"],
        "lambda_projected": lam_all[mask],
        "projected_gradient_rms": projected_rms[mask],
        "active_activity_threshold": float(activity_threshold),
        "lambda_projection_scope": projection["projection_scope"],
        "lambda_projection_samples": projection["projection_samples"],
        "optimizer_state_complete": projection["optimizer_state_complete"],
        "n_units": n_units,
        "n_active": int(mask.sum()),
        "active_mask": mask.copy(),
        "active_unit_indices": np.flatnonzero(mask),
        "active_mask_source": mask_source,
        "candidate_active_mask": candidate_mask.copy(),
        "active_mask_mismatch_fraction": float(np.mean(mask != candidate_mask)),
        "frozen_fraction": float(1.0 - candidate_mask.mean()),
        "active_mask_fallback": bool(active_mask_fallback),
        "gate_mean": np.mean(gates, axis=(0, 1))[mask],
        "transport_decay_rate": 1.0 / tau_gate,
    }


def _train_copy_task(*, model, optimizer, batch_size, seq_len, delay, input_dim,
                     train_steps, device, base_seed, task_type: str = "linear_copy",
                     monitor=None, pre_step=None, post_step=None,
                     task_batch_kwargs=None) -> tuple[float, float]:
    """Train `model` in place on the configured delay/horizon task.

    Returns (initial, final) held-out MSE so the caller can check the network
    actually learned the target.
    """
    torch = _torch()
    batch_kwargs = dict(task_batch_kwargs or {})

    def task_loss(batch_seed):
        x, y = _make_delay_batch(
            batch_size, seq_len, delay, input_dim, device, batch_seed,
            task_type=task_type, **batch_kwargs,
        )
        pred = model(x)
        start = min(delay, seq_len - 1)
        return torch.nn.functional.mse_loss(pred[:, start:, :], y[:, start:, :])

    with torch.no_grad():
        initial = float(task_loss(base_seed + 10_000).detach().cpu())
    for step in range(train_steps):
        optimizer.zero_grad(set_to_none=True)
        loss = task_loss(base_seed + step)
        loss.backward()
        if pre_step is not None:
            pre_step(step)
        optimizer.step()
        if post_step is not None:
            post_step(step)
        if monitor is not None:
            monitor(step)
    with torch.no_grad():
        final = float(task_loss(base_seed + 20_000).detach().cpu())
    return initial, final


@dataclass
class EmergentPoint:
    knob_value: float
    beta_hat: float                 # EMERGENT GELR exponent
    beta_hat_gate: float            # gate-transport-only exponent (Gamma)
    fisher_stability: float         # S_F = beta_hat^gamma
    fisher_information: float       # beta_hat^{-gamma}
    lambda_ratio: float             # AdamW sandwich: max/min Lambda
    effective_rank: float           # rank guard on the trained representation
    horizon_h_n: float              # Hat_H_N at the primary budget N
    log_horizon: float              # R_hat_N = log Hat_H_N
    base_final_loss: float
    base_task_learned: bool
    beta_stationary: bool = False
    beta_stationarity_rel_span: float = float("nan")
    task_beta_mean: float = float("nan")   # mean beta_hat across fresh horizon nets
    task_beta_std: float = float("nan")    # spread of those betas
    beta_drift: float = float("nan")       # |task_beta_mean - base beta_hat|
    tau_gelr: list[float] = field(default_factory=list)
    beta_trace: list[float] = field(default_factory=list)
    horizon_by_budget: dict = field(default_factory=dict)   # N -> log Hat_H_N
    per_lag_r2: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Config helpers (fallback-YAML compatible: scalar min/max/num triples only).
# --------------------------------------------------------------------------- #
def _geomspace_int(lo: float, hi: float, num: int) -> list[int]:
    vals = np.geomspace(float(lo), float(hi), int(num))
    return sorted({max(1, int(round(v))) for v in vals})


def _linspace(lo: float, hi: float, num: int) -> list[float]:
    return [float(v) for v in np.linspace(float(lo), float(hi), int(num))]


def _emergent_cfg(config: dict) -> dict:
    """Read the `emergent` section with theory/profile-consistent defaults."""
    e = dict(config.get("emergent", {}))
    theory = config.get("theory", {})
    prof = config.get("profile", {})
    defaults = {
        "knob": "recurrent_scale",
        "knob_min": 0.4, "knob_max": 1.3, "num_knob": 5,
        "hidden_size": 48, "input_dim": 4,
        "sequence_length": 96, "base_delay": 8,
        "base_train_steps": 200, "horizon_train_steps": 120,
        "batch_size": 16, "learning_rate": 3e-3, "weight_decay": 1e-2,
        "task_type": "linear_copy",
        "gate_bias_spread": 1.0,
        "gate_init": "chrono", "tau_init_max": 25.0,
        "gate_input_scale": 0.1, "gate_recurrent_scale": 0.1,
        "gelr_probe_batch_size": 16, "gelr_probe_sequence_length": 96,
        "min_effective_rank": 3.0,
        "lag_min": 2, "lag_max": 48, "num_lags": 7,
        "sample_budget_n": 24, "sample_budget_n2": 48,  # two budgets for the log-N scaling
        "horizon_threshold": 0.5,
        "tau_min": 1.0, "tau_max": 400.0, "tail_fraction": 0.30,
        "beta_estimator": "truncated_tail_mle", "gelr_support": "empirical",
        "gamma": float(theory.get("gamma", 2.5)),
        "alpha_jump": float(theory.get("alpha_jump", 1.5)),
        "device": "auto", "num_threads": 1,
        "seed": int(prof.get("seed", 0)),
    }
    defaults.update({k: e[k] for k in e})
    return defaults


# --------------------------------------------------------------------------- #
# One emergent operating point.
# --------------------------------------------------------------------------- #
def _run_operating_point(cfg: dict, knob_value: float, seed: int) -> EmergentPoint:
    torch = _torch()
    device = _select_device(str(cfg["device"]))
    if device.type == "cpu":
        torch.set_num_threads(int(cfg["num_threads"]))

    hidden = int(cfg["hidden_size"]); input_dim = int(cfg["input_dim"])
    seq_len = int(cfg["sequence_length"]); batch = int(cfg["batch_size"])
    lr = float(cfg["learning_rate"]); wd = float(cfg["weight_decay"])
    rec_scale = knob_value if cfg["knob"] == "recurrent_scale" else float(cfg.get("recurrent_scale", 0.7))
    lr = knob_value if cfg["knob"] == "learning_rate" else lr
    wd = knob_value if cfg["knob"] == "weight_decay" else wd

    # --- 1. Base training: let the gate spectrum emerge -------------------- #
    model = _build_free_gate_rnn(input_dim, hidden, rec_scale, float(cfg["gate_bias_spread"]),
                                 device, seed, gate_init=str(cfg["gate_init"]),
                                 tau_init_max=float(cfg["tau_init_max"]),
                                 gate_input_scale=float(cfg["gate_input_scale"]),
                                 gate_recurrent_scale=float(cfg["gate_recurrent_scale"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    beta_trace: list[float] = []
    monitor_every = max(1, int(cfg["base_train_steps"]) // max(6, 3 * int(cfg.get("stationary_window", 4))))

    def monitor(step: int) -> None:
        if step % monitor_every != 0 and step + 1 != int(cfg["base_train_steps"]):
            return
        try:
            b, _ = _estimate_model_beta(
                model, optimizer, lr, cfg, measure_optimizer=False
            )
        except Exception:
            return
        if b == b and 0.0 < b < 50.0:
            beta_trace.append(float(b))

    _, base_final = _train_copy_task(
        model=model, optimizer=optimizer, batch_size=batch, seq_len=seq_len,
        delay=int(cfg["base_delay"]), input_dim=input_dim,
        train_steps=int(cfg["base_train_steps"]), device=device, base_seed=seed,
        task_type=str(cfg.get("task_type", "linear_copy")),
        monitor=monitor,
    )

    # --- 2. Emergent beta_hat from the GELR spectrum mu = Lambda * Gamma ---- #
    beta_hat, beta_info = _estimate_model_beta(model, optimizer, lr, cfg)
    tau_gelr = np.asarray(beta_info["tau_gelr"], dtype=float)
    beta_hat_gate = float(beta_info["beta_hat_gate"])
    gamma = float(cfg["gamma"])
    fisher_info = beta_hat ** (-gamma) if beta_hat > 0 else float("inf")
    fisher_stab = beta_hat ** gamma
    if not beta_trace or abs(beta_trace[-1] - beta_hat) > 1e-10:
        beta_trace.append(float(beta_hat))
    window = int(cfg.get("stationary_window", 4))
    if len(beta_trace) >= window:
        tail_trace = np.asarray(beta_trace[-window:], dtype=float)
        beta_stationarity_rel_span = float(
            (np.max(tail_trace) - np.min(tail_trace)) / (abs(np.mean(tail_trace)) + 1e-12)
        )
        beta_stationary = bool(beta_stationarity_rel_span <= float(cfg.get("stationary_rel_tol", 0.05)))
    else:
        beta_stationarity_rel_span = float("nan")
        beta_stationary = False

    # --- 3. Rank guard: effective rank of the trained representation -------- #
    with torch.no_grad():
        gen = torch.Generator(device="cpu"); gen.manual_seed(seed + 30_000)
        x_probe = torch.randn(1, max(seq_len, 512), input_dim, generator=gen).to(device)
        states = model.hidden_states(x_probe)[0].detach().cpu().numpy()
    eff_rank = effective_rank(states, washout=min(64, states.shape[0] // 8))

    # --- 4. Learnability horizon by end-to-end trainability ---------------- #
    lags = _geomspace_int(cfg["lag_min"], min(int(cfg["lag_max"]), seq_len - 1), cfg["num_lags"])
    budgets = [int(cfg["sample_budget_n"])]
    if int(cfg.get("sample_budget_n2", 0)) > budgets[0]:
        budgets.append(int(cfg["sample_budget_n2"]))
    horizon_by_budget: dict[int, float] = {}
    per_lag_r2_primary: dict[int, float] = {}
    task_betas: list[float] = []  # beta_hat of the fresh horizon-task networks
    for bi, N in enumerate(budgets):
        per_lag = []
        for lag in lags:
            r2, beta_task = _trainability_r2(
                cfg=cfg, knob_value=knob_value, device=device, lag=lag,
                sample_budget_N=N, seed=seed + 7_000 * (bi + 1) + 31 * lag,
            )
            per_lag.append((lag, r2))
            if 0.0 < beta_task < 50.0:
                task_betas.append(beta_task)
        h_n = _horizon_from_curve(per_lag, threshold=float(cfg["horizon_threshold"]))
        horizon_by_budget[N] = math.log(h_n) if h_n > 0 else float("nan")
        if bi == 0:
            per_lag_r2_primary = {l: r for l, r in per_lag}
            h_n_primary = h_n

    # beta-stability diagnostic: spread of the fresh horizon-network betas vs the
    # base-network beta_hat (the scientific caveat Lorenzo flagged).
    if task_betas:
        tb = np.asarray(task_betas, dtype=float)
        task_beta_mean = float(tb.mean()); task_beta_std = float(tb.std())
        beta_drift = float(abs(task_beta_mean - beta_hat))
    else:
        task_beta_mean = task_beta_std = beta_drift = float("nan")

    return EmergentPoint(
        knob_value=float(knob_value),
        beta_hat=float(beta_hat), beta_hat_gate=float(beta_hat_gate),
        fisher_stability=float(fisher_stab), fisher_information=float(fisher_info),
        lambda_ratio=float(beta_info["lambda_ratio"]), effective_rank=float(eff_rank),
        horizon_h_n=float(h_n_primary), log_horizon=float(horizon_by_budget[budgets[0]]),
        base_final_loss=float(base_final),
        base_task_learned=bool(base_final < 0.5),
        beta_stationary=beta_stationary,
        beta_stationarity_rel_span=beta_stationarity_rel_span,
        task_beta_mean=task_beta_mean, task_beta_std=task_beta_std, beta_drift=beta_drift,
        tau_gelr=[float(t) for t in tau_gelr],
        beta_trace=[float(b) for b in beta_trace],
        horizon_by_budget={int(k): float(v) for k, v in horizon_by_budget.items()},
        per_lag_r2={int(k): float(v) for k, v in per_lag_r2_primary.items()},
    )


def _trainability_r2(*, cfg: dict, knob_value: float, device: Any, lag: int,
                     sample_budget_N: int, seed: int) -> tuple[float, float]:
    """Train a fresh same-config network END-TO-END on the lag/window task using a
    fixed sample budget, then score held-out R^2. This is the sample-complexity
    measurement: the budget N (not decoder capacity) is the binding constraint.

    Returns (held_out_r2, beta_hat_of_this_task_network). The second value feeds the
    beta-stability diagnostic: beta_hat is read on the BASE network, but each horizon
    point trains a fresh network, so we check those fresh betas stay near the base."""
    torch = _torch()
    hidden = int(cfg["hidden_size"]); input_dim = int(cfg["input_dim"])
    seq_len = int(cfg["sequence_length"]); batch = int(cfg["batch_size"])
    lr = float(cfg["learning_rate"]); wd = float(cfg["weight_decay"])
    rec_scale = knob_value if cfg["knob"] == "recurrent_scale" else float(cfg.get("recurrent_scale", 0.7))
    lr = knob_value if cfg["knob"] == "learning_rate" else lr
    wd = knob_value if cfg["knob"] == "weight_decay" else wd

    model = _build_free_gate_rnn(input_dim, hidden, rec_scale, float(cfg["gate_bias_spread"]),
                                 device, seed, gate_init=str(cfg["gate_init"]),
                                 tau_init_max=float(cfg["tau_init_max"]),
                                 gate_input_scale=float(cfg["gate_input_scale"]),
                                 gate_recurrent_scale=float(cfg["gate_recurrent_scale"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    # Fixed training pool of exactly N sequences (the sample budget).
    x_tr, y_tr = _make_delay_batch(
        int(sample_budget_N), seq_len, lag, input_dim, device, seed + 1,
        task_type=str(cfg.get("task_type", "linear_copy")),
    )
    start = min(lag, seq_len - 1)
    for step in range(int(cfg["horizon_train_steps"])):
        optimizer.zero_grad(set_to_none=True)
        pred = model(x_tr)
        loss = torch.nn.functional.mse_loss(pred[:, start:, :], y_tr[:, start:, :])
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        x_te, y_te = _make_delay_batch(
            max(8, batch), seq_len, lag, input_dim, device, seed + 99,
            task_type=str(cfg.get("task_type", "linear_copy")),
        )
        pred = model(x_te)[:, start:, 0].reshape(-1).detach().cpu().numpy()
        target = y_te[:, start:, 0].reshape(-1).detach().cpu().numpy()
    beta_task, _ = _estimate_model_beta(model, optimizer, lr, cfg)
    target = target - target.mean(); pred = pred - pred.mean()
    denom = float(np.dot(target, target) * np.dot(pred, pred))
    if denom <= 0:
        return 0.0, float(beta_task)
    r2 = float(min(max(np.dot(pred, target) ** 2 / (denom + 1e-30), 0.0), 1.0))
    return r2, float(beta_task)


def _horizon_from_curve(per_lag: list[tuple[int, float]], threshold: float) -> float:
    """Largest lag with held-out R^2 >= threshold; log-interpolate the crossing."""
    valid = [(l, r) for l, r in per_lag if r == r]
    if not valid:
        return float("nan")
    valid.sort(key=lambda t: t[0])
    above = [i for i, (l, r) in enumerate(valid) if r >= threshold]
    if not above:
        return float(valid[0][0])  # nothing resolved: horizon at the floor
    i = above[-1]
    l_i, r_i = valid[i]
    if i + 1 < len(valid) and valid[i + 1][1] < threshold:
        l_j, r_j = valid[i + 1]
        f = (r_i - threshold) / (r_i - r_j + 1e-12)
        return float(math.exp(math.log(l_i) + f * (math.log(l_j) - math.log(l_i))))
    return float(l_i)


def _is_valid_front_point(p: EmergentPoint, cfg: dict) -> bool:
    """Whether an emergent point is admissible for the manuscript front.

    Smoke runs are allowed to produce diagnostic points outside the RSB. They
    should still be written to disk, but they must not be used to estimate the
    reach--Fisher slope or endpoint reductions. The manuscript front lives in
    beta in (0,1), requires that the trained network has learned the base task,
    and requires a non-floor horizon plus a healthy rank guard.
    """
    floor = float(cfg["lag_min"])
    min_rank = float(cfg.get("min_effective_rank", 3.0))
    return bool(
        0.0 < p.beta_hat < 1.0
        and p.base_task_learned
        and p.log_horizon == p.log_horizon
        and p.horizon_h_n > floor
        and p.effective_rank >= min_rank
    )


# --------------------------------------------------------------------------- #
# Entry point (run.py calls this).
# --------------------------------------------------------------------------- #
def run(config: dict, output_dir: Path) -> dict:
    cfg = _emergent_cfg(config)
    knob_values = _linspace(cfg["knob_min"], cfg["knob_max"], cfg["num_knob"])
    base_seed = int(cfg["seed"])
    ka = kappa_alpha(float(cfg["alpha_jump"]))
    gamma = float(cfg["gamma"])
    primary_N = int(cfg["sample_budget_n"])

    points: list[EmergentPoint] = []
    for i, w in enumerate(knob_values):
        points.append(_run_operating_point(cfg, knob_value=w, seed=base_seed + 101 * i))
    points.sort(key=lambda p: p.beta_hat)
    valid_points = [p for p in points if _is_valid_front_point(p, cfg)]

    # --- KL-Fisher gamma across adjacent emergent spectra ------------------ #
    gamma_kl = None
    if len(valid_points) >= 3:
        betas_kl, fishers_kl = [], []
        for a, b in zip(valid_points[:-1], valid_points[1:]):
            ta, tb = np.asarray(a.tau_gelr), np.asarray(b.tau_gelr)
            if ta.size >= 2 and tb.size >= 2 and abs(b.beta_hat - a.beta_hat) > 1e-6:
                try:
                    I = fisher_information_kl(ta, tb, a.beta_hat, b.beta_hat)
                except ValueError:
                    continue
                if I > 0:
                    betas_kl.append(0.5 * (a.beta_hat + b.beta_hat)); fishers_kl.append(I)
        if len(betas_kl) >= 2:
            gamma_kl = fit_gamma(betas_kl, fishers_kl)
    valid_beta_span = (
        valid_points[-1].beta_hat - valid_points[0].beta_hat
        if len(valid_points) >= 2 else 0.0
    )
    gamma_kl_valid = bool(gamma_kl is not None and gamma_kl > 0.0 and valid_beta_span >= 0.25)

    # --- Scaling read-outs -------------------------------------------------- #
    betas = [p.beta_hat for p in valid_points]
    log_h = [p.log_horizon for p in valid_points]
    inv_beta_slope = horizon_inv_beta_slope(betas, log_h) if len(valid_points) >= 2 else None
    predicted_inv_beta_slope = math.log(primary_N) / ka

    # log-N scaling at each operating point (needs >=2 budgets)
    logN_rows = []
    for p in points:
        bs = sorted(p.horizon_by_budget)
        if len(bs) >= 2:
            slope = horizon_logN_slope(bs, [p.horizon_by_budget[b] for b in bs])
            logN_rows.append({
                "beta_hat": p.beta_hat, "valid_front_point": _is_valid_front_point(p, cfg),
                "logN_slope": slope,
                "predicted_logN_slope": 1.0 / (ka * p.beta_hat) if p.beta_hat > 0 else None,
            })

    # reach--Fisher front: log R_N vs log S_F, predict -1/gamma
    front_pts = [(p.fisher_stability, math.exp(p.log_horizon))
                 for p in valid_points if p.log_horizon == p.log_horizon and p.fisher_stability > 0]
    front_slope = _loglog_slope(front_pts) if len(front_pts) >= 2 else None

    rows = [{
        "knob_value": p.knob_value, "beta_hat": p.beta_hat, "beta_hat_gate": p.beta_hat_gate,
        "fisher_stability": p.fisher_stability, "fisher_information": p.fisher_information,
        "fisher_stability_reference": p.fisher_stability,
        "fisher_information_reference": p.fisher_information,
        "lambda_ratio": p.lambda_ratio, "effective_rank": p.effective_rank,
        "horizon_h_n": p.horizon_h_n, "log_horizon": p.log_horizon,
        "base_final_loss": p.base_final_loss,
        "base_task_learned": int(p.base_task_learned),
        "beta_stationary": int(p.beta_stationary),
        "beta_stationarity_rel_span": p.beta_stationarity_rel_span,
        "task_beta_mean": p.task_beta_mean, "task_beta_std": p.task_beta_std,
        "beta_drift": p.beta_drift,
        "valid_front_point": int(_is_valid_front_point(p, cfg)),
    } for p in points]
    write_csv(output_dir / "emergent_front.csv", rows)
    save_arrays(output_dir / "emergent_spectra.npz",
                **{f"tau_gelr_{i}": np.asarray(p.tau_gelr) for i, p in enumerate(points)},
                **{f"beta_trace_{i}": np.asarray(p.beta_trace) for i, p in enumerate(points)})

    endpoints = None
    if valid_points:
        endpoints = {
            "lower_beta_point": {"beta_hat": valid_points[0].beta_hat,
                                 "fisher_information": valid_points[0].fisher_information,
                                 "fisher_stability": valid_points[0].fisher_stability},
            "upper_beta_point": {"beta_hat": valid_points[-1].beta_hat,
                                 "fisher_stability": valid_points[-1].fisher_stability},
        }

    summary = {
        "experiment": "emergent",
        "knob": cfg["knob"], "num_points": len(points),
        "num_valid_front_points": len(valid_points),
        "validity_gate": "0 < beta_hat < 1, base_task_learned, non-floor horizon, effective_rank >= min_effective_rank",
        "min_effective_rank": float(cfg.get("min_effective_rank", 3.0)),
        "kappa_alpha": ka, "gamma": gamma, "primary_sample_budget_N": primary_N,
        "beta_hat_range": [points[0].beta_hat, points[-1].beta_hat] if points else None,
        "valid_beta_hat_range": [valid_points[0].beta_hat, valid_points[-1].beta_hat] if valid_points else None,
        "base_task_learned_fraction": (
            sum(1 for p in points if p.base_task_learned) / len(points) if points else None
        ),
        "beta_stationary_fraction": (
            sum(1 for p in points if p.beta_stationary) / len(points) if points else None
        ),
        "beta_stationarity_rel_span_max": max(
            (p.beta_stationarity_rel_span for p in points
             if p.beta_stationarity_rel_span == p.beta_stationarity_rel_span),
            default=None,
        ),
        "rank_guard_min": min((p.effective_rank for p in points), default=None),
        "lambda_ratio_max": max((p.lambda_ratio for p in points), default=None),
        "beta_drift_max": max((p.beta_drift for p in valid_points
                               if p.beta_drift == p.beta_drift), default=None),
        "beta_stability_note": (
            "beta_drift = |mean(beta_hat of fresh horizon-task nets) - base beta_hat| "
            "per operating point; large drift means the horizon nets do not operate at "
            "the base beta_hat and the front pairing (S_F, R_N) is weakened there"
        ),
        "inv_beta_horizon_slope": inv_beta_slope,
        "predicted_inv_beta_horizon_slope": predicted_inv_beta_slope,
        "logN_horizon_slopes": logN_rows,
        "reach_fisher_front_slope": front_slope,
        "predicted_reach_fisher_front_slope": -1.0 / gamma,
        "reach_fisher_front_status": (
            "diagnostic analytic beta-scaling projection; not an empirical Fisher estimate"
        ),
        "gamma_kl_across_emergent_spectra": gamma_kl if gamma_kl_valid else None,
        "gamma_kl_raw": gamma_kl,
        "gamma_kl_status": (
            "valid" if gamma_kl_valid else
            "diagnostic only / unreliable at this scale; requires positive fit and wider beta span"
        ),
        "endpoints": endpoints,
        "endpoint_status": (
            "beta-ordered endpoint proxies only; actual det-F and top-Lyapunov "
            "diagnostics are not yet implemented in this module"
        ),
        "note": (
            "beta EMERGES from training (free gates, no spectral anchor). The horizon "
            "is the end-to-end trainability sample-complexity Hat_H_N, not a frozen "
            "decoder or autocorrelation proxy. The beta^gamma Fisher coordinate is an "
            "analytic reference only; empirical Fisher claims belong to Experiment 2. "
            "Slope/endpoints are computed only from "
            "valid_front_point rows; out-of-domain smoke points are diagnostics, not "
            "evidence."
        ),
    }
    write_json(output_dir / "summary.json", summary)
    return {
        "num_points": len(points),
        "beta_hat_range": summary["beta_hat_range"],
        "reach_fisher_front_slope": front_slope,
        "predicted_reach_fisher_front_slope": -1.0 / gamma,
        "inv_beta_horizon_slope": inv_beta_slope,
        "predicted_inv_beta_horizon_slope": predicted_inv_beta_slope,
    }


def _loglog_slope(points: list[tuple[float, float]]) -> float | None:
    xs = np.log(np.asarray([p[0] for p in points], dtype=float))
    ys = np.log(np.asarray([p[1] for p in points], dtype=float))
    m = np.isfinite(xs) & np.isfinite(ys)
    if m.sum() < 2:
        return None
    return float(np.polyfit(xs[m], ys[m], 1)[0])
