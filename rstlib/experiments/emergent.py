"""DiagGate RNN construction and projected AdamW measurements.

These shared primitives support the current trained-network experiments.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np


def _torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The trained-network experiments require PyTorch. Install a torch build "
            "appropriate for this machine."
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
                         gate_recurrent_scale: float = 0.1,
                         gate_tau_max: float | None = None):
    """Paper-aligned DiagGate RNN with free, input/state-dependent gates.

    The unbounded default uses the manuscript's per-neuron multi-gate form,

    ``s_t = sigmoid(W_s x_t + U_s h_{t-1} + b_s)``
    ``h_t = (1-s_t) h_{t-1} + s_t tanh(W_h x_t + U_h h_{t-1} + b_h)``.

    ``gate_logit`` is retained as the name of ``b_s`` because the online Exp1
    actuator injects controlled drift/diffusion into that base log-rate chart.
    ``W_s`` and ``U_s`` remain fully trainable and unanchored, so the realized
    gate trajectories and transport spectrum are input- and state-dependent.
    Chrono initialization applies only to ``b_s``.
    An optional realized-gate floor bounds transport times, not the closure
    domain or the shape of the stationary law. Legacy callers have no floor.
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
            from rstlib.core.rnn_command import transport_gate_floor
            self.gate_floor = transport_gate_floor(gate_tau_max) if gate_tau_max is not None else 0.0
            if self.gate_floor:
                self.register_buffer("_gate_floor_tensor", torch.tensor(self.gate_floor))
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
            initial = g0.clone()
            if self.gate_floor:
                initial = self.gate_logit_from_gate(torch.sigmoid(initial))
            self.gate_logit = torch.nn.Parameter(initial)
            self.readout = torch.nn.Linear(hidden_size, 1)
            self.input_dim = int(input_dim)
            self.hidden_size = int(hidden_size)

        def gate_from_logit(self, value):
            gate = torch.sigmoid(value)
            return torch.add(self._gate_floor_tensor, gate, alpha=1.0-self.gate_floor) if self.gate_floor else gate

        def gate_logit_from_gate(self, gate):
            if self.gate_floor:
                gate = (gate - self.gate_floor) / (1.0 - self.gate_floor)
                if not bool(((gate > 0) & (gate < 1)).all()):
                    raise ValueError("bias-implied gate lies outside the bounded gate chart")
            return torch.logit(gate)

        def _roll(self, x, mode: str, initial_state=None, return_state=False):
            batch, steps, _ = x.shape
            h = (torch.zeros(batch, self.w_rec.shape[0], device=x.device)
                 if initial_state is None else initial_state)
            outs, states, gates, proposals, previous_states, gate_derivatives = [], [], [], [], [], []
            for t in range(steps):
                h_previous = h
                logits = (
                    x[:, t, :] @ self.w_gate.T
                    + h_previous @ self.u_gate.T
                    + self.gate_logit
                )
                gate = self.gate_from_logit(logits)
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
                    if self.gate_floor:
                        raw_gate = torch.sigmoid(logits)
                        gate_derivatives.append((1.0-self.gate_floor)*raw_gate*(1.0-raw_gate))
                    proposals.append(proposal)
                    previous_states.append(h_previous)
                else:
                    raise ValueError("mode must be outputs, states, or diagnostics")
            if mode == "outputs":
                return torch.stack(outs, dim=1)
            if mode == "states":
                result = torch.stack(states, dim=1)
                return (result, h) if return_state else result
            diagnostics = {
                "inputs": x,
                "states": torch.stack(states, dim=1),
                "previous_states": torch.stack(previous_states, dim=1),
                "gates": torch.stack(gates, dim=1),
                "proposals": torch.stack(proposals, dim=1),
            }
            if self.gate_floor:
                diagnostics["gate_derivatives"] = torch.stack(gate_derivatives, dim=1)
            return diagnostics

        def forward(self, x):
            return self._roll(x, mode="outputs")

        def hidden_states(self, x, initial_state=None, return_state=False):
            return self._roll(x, mode="states", initial_state=initial_state, return_state=return_state)

        def transport_diagnostics(self, x):
            return self._roll(x, mode="diagnostics")

    return _Module().to(device)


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
    floor = getattr(model, "gate_floor", 0.0)
    if floor:
        # Recovering this from the rounded realized gate would lose small
        # but nonzero derivatives when the output rounds to the floor.
        derivative = diagnostics["gate_derivatives"].detach().cpu().numpy().astype(float)
        gate_derivative = derivative.reshape(-1, derivative.shape[-1])
    else:
        gate_derivative = gate * (1.0 - gate)
    if max_samples > 0 and x.shape[0] > max_samples:
        indices = np.linspace(0, x.shape[0] - 1, max_samples, dtype=int)
        x = x[indices]
        previous = previous[indices]
        proposal = proposal[indices]
        gate = gate[indices]
        gate_derivative = gate_derivative[indices]

    x_sq = x * x
    previous_sq = previous * previous
    candidate_sq = (gate * (1.0 - proposal * proposal)) ** 2
    gate_sq = (((proposal - previous) * gate_derivative) ** 2 if floor
               else ((proposal - previous) * gate * (1.0 - gate)) ** 2)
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
