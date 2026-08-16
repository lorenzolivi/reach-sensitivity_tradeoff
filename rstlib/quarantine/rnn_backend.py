"""PyTorch multi-gate RNN backend for quarantined forced-spectrum sanity checks.

The real RNN modality. It builds a per-neuron gated RNN whose gate biases realize
a prescribed time-scale spectrum, trains it with AdamW on a delayed-copy task, and
then *measures* the three front axes from the trained network:

  - beta : exponent of the GELR effective-rate spectrum mu = Lambda * Gamma,
           estimated by the configured spectrum estimator. The default RNN
           baseline uses a truncated-Pareto MLE because the prescribed spectrum
           is finite by construction.
  - dynamical diagnostic: autocorrelation log-memory horizon under white-noise
           drive. This is not the manuscript's learnability horizon R_N. Linear
           memory capacity is retained as a diagnostic because the controlled
           diagonal-reservoir baseline shows MC is rank-limited, not tail reach.
  - Fisher: the spectra are returned so the experiment can estimate I-hat(beta)
            by KL across adjacent beta (see rstlib.core.measurement).

Gate modes:
  - frozen  : gate biases fixed (baseline; spectrum cannot drift).
  - anchored: gate biases trained with a weak spectral anchor toward the target.
  - free    : gate biases trained, no anchor (stress test).

This quarantined backend can still run ``lambda_mode=uniform`` as a gate-spectrum
sanity diagnostic. Validation experiments should measure the full AdamW GELR
spectrum with ``lambda_mode=adamw`` unless an ablation explicitly says otherwise.

The scientific reductions (MC, KL-Fisher, GELR combine) live in rstlib and are
unit-tested without torch; this module is the training glue around them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rstlib.core.forced_spectrum import beta_estimator, gate_from_tau
from rstlib.core.math_utils import quantile
from rstlib.core.measurement import gelr_effective_rates
# memory_capacity / autocorrelation_reach are QUARANTINED (not validation objects).
# This module is the quarantined forced-spectrum sanity tool, not validation evidence.
from rstlib.quarantine.observables import autocorrelation_reach, memory_capacity


@dataclass
class RNNRunResult:
    beta_hat: float                 # GELR spectrum exponent (the measured beta)
    beta_hat_gate: float            # gate-transport spectrum exponent (Gamma only)
    reach: float                    # legacy alias: autocorrelation diagnostic, not R_N
    memory_capacity: float          # diagnostic reach control, not the front axis
    ac_integrated_timescale: float
    ac_log_memory_horizon: float
    reach_proxy: float              # log high-quantile tau (legacy proxy, kept)
    fisher_information_hat: float   # beta_hat^{-gamma} placeholder until cross-beta KL
    fisher_stability_hat: float
    tau_gelr: list[float] = field(default_factory=list)   # for cross-beta KL Fisher
    lambda_min: float = 0.0
    lambda_max: float = 0.0
    lambda_ratio: float = 1.0
    lambda_min_raw: float = 0.0
    lambda_max_raw: float = 0.0
    lambda_ratio_raw: float = 1.0
    quasi_stationary: bool = False
    beta_hat_std: float = 0.0
    initial_loss: float = 0.0
    final_loss: float = 0.0
    validation_loss: float = 0.0
    gate_drift_l2: float = 0.0
    min_tau: float = 0.0
    max_tau: float = 0.0
    mean_tau: float = 0.0
    min_gate: float = 0.0
    max_gate: float = 0.0


def _torch():
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "The RNN modality requires PyTorch. Install torch or run "
            "--modality theory instead."
        ) from exc
    return torch


def select_device(requested: str = "auto"):
    torch = _torch()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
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


class MultiGateRNN:
    """Per-neuron gated RNN: h_t = (1-s)⊙h_{t-1} + s⊙tanh(W_in x + W_rec h + b)."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        gate_biases: list[float],
        recurrent_scale: float,
        gate_mode: str,
        device: Any,
        seed: int,
    ) -> None:
        torch = _torch()
        torch.manual_seed(seed)

        class _Module(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                scale_in = 1.0 / math.sqrt(max(1, input_dim))
                scale_rec = recurrent_scale / math.sqrt(max(1, hidden_size))
                self.w_in = torch.nn.Parameter(torch.randn(hidden_size, input_dim) * scale_in)
                self.w_rec = torch.nn.Parameter(torch.randn(hidden_size, hidden_size) * scale_rec)
                self.bias = torch.nn.Parameter(torch.zeros(hidden_size))
                self.gate_bias = torch.nn.Parameter(torch.tensor(gate_biases, dtype=torch.float32))
                if gate_mode == "frozen":
                    self.gate_bias.requires_grad_(False)
                self.readout = torch.nn.Linear(hidden_size, 1)

            def _roll(self, x, collect_states):
                batch, steps, _ = x.shape
                h = torch.zeros(batch, self.w_rec.shape[0], device=x.device)
                gate = torch.sigmoid(self.gate_bias)
                outs, states = [], []
                for t in range(steps):
                    proposal = torch.tanh(x[:, t, :] @ self.w_in.T + h @ self.w_rec.T + self.bias)
                    h = (1.0 - gate) * h + gate * proposal
                    if collect_states:
                        states.append(h)
                    else:
                        outs.append(self.readout(h))
                if collect_states:
                    return torch.stack(states, dim=1)        # (batch, steps, H)
                return torch.stack(outs, dim=1)              # (batch, steps, 1)

            def forward(self, x):
                return self._roll(x, collect_states=False)

            def hidden_states(self, x):
                return self._roll(x, collect_states=True)

        self.module = _Module().to(device)


def _make_delay_batch(batch_size, seq_len, delay, device, seed):
    torch = _torch()
    gen = torch.Generator(device="cpu")  # CPU generator is portable across devices
    gen.manual_seed(seed)
    x = torch.randn(batch_size, seq_len, 1, generator=gen).to(device)
    y = torch.zeros(batch_size, seq_len, 1, device=device)
    if delay < seq_len:
        y[:, delay:, 0] = x[:, :-delay, 0]
    return x, y


def _taus_from_gate_biases(gate_biases: list[float]) -> list[float]:
    taus = []
    for bias in gate_biases:
        gate = 1.0 / (1.0 + math.exp(-bias))
        gate = min(max(gate, 1e-12), 1.0 - 1e-12)
        taus.append(-1.0 / math.log(1.0 - gate))
    return taus


def _adamw_neuron_rates(optimizer, gate_bias_param, lr: float, eps: float = 1e-8) -> np.ndarray:
    """Per-neuron AdamW rate Lambda_q = lr / (sqrt(v_q) + eps) from the optimizer
    second moment of the gate-bias parameter. Falls back to a uniform rate if the
    state is absent (e.g. frozen gates or before any step)."""
    torch = _torch()
    state = optimizer.state.get(gate_bias_param, {})
    v = state.get("exp_avg_sq")
    if v is None:
        n = gate_bias_param.shape[0]
        return np.full(n, lr, dtype=float)
    with torch.no_grad():
        rate = lr / (torch.sqrt(v) + eps)
    return rate.detach().cpu().numpy().astype(float)


def train_forced_spectrum_rnn(
    *,
    gate_biases: list[float],
    tau_initial: list[float],
    beta_target: float,
    theory: dict,
    spectrum: dict,
    rnn_config: dict,
    seed: int,
) -> RNNRunResult:
    torch = _torch()
    device = select_device(str(rnn_config.get("device", "auto")))
    if device.type == "cpu":
        torch.set_num_threads(int(rnn_config.get("num_threads", 1)))

    hidden_size = len(gate_biases)
    input_dim = int(rnn_config.get("input_dim", 1))
    batch_size = int(rnn_config.get("batch_size", 16))
    seq_len = int(rnn_config.get("sequence_length", 64))
    delay = int(rnn_config.get("delay", max(1, seq_len // 8)))
    train_steps = int(rnn_config.get("train_steps", 60))
    lr = float(rnn_config.get("learning_rate", 3e-3))
    weight_decay = float(rnn_config.get("weight_decay", 1e-2))
    recurrent_scale = float(rnn_config.get("recurrent_scale", 0.7))
    gate_mode = str(rnn_config.get("gate_mode", "anchored"))
    anchor_weight = float(rnn_config.get("anchor_weight", 0.3))
    tail_fraction = float(spectrum["tail_fraction"])
    beta_estimator_method = str(rnn_config.get("beta_estimator", "truncated_mle"))
    reach_q = float(spectrum.get("reach_quantile", 0.95))
    measure_every = max(1, int(rnn_config.get("measure_every", max(1, train_steps // 6))))
    stat_window = int(rnn_config.get("stationary_window", 4))
    stat_tol = float(rnn_config.get("stationary_rel_tol", 0.05))
    lambda_mode = str(rnn_config.get("lambda_mode", "uniform"))

    wrapper = MultiGateRNN(
        input_dim=input_dim, hidden_size=hidden_size, gate_biases=gate_biases,
        recurrent_scale=recurrent_scale, gate_mode=gate_mode, device=device, seed=seed,
    )
    model = wrapper.module
    prescribed_bias = torch.tensor(gate_biases, dtype=torch.float32, device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    def task_loss(batch_seed: int):
        x, y = _make_delay_batch(batch_size, seq_len, delay, device, batch_seed)
        pred = model(x)
        start = min(delay, seq_len - 1)
        return torch.nn.functional.mse_loss(pred[:, start:, :], y[:, start:, :])

    with torch.no_grad():
        initial_loss = float(task_loss(seed + 10_000).detach().cpu())

    beta_trace: list[float] = []
    final_loss = initial_loss
    for step in range(train_steps):
        optimizer.zero_grad(set_to_none=True)
        loss = task_loss(seed + step)
        if gate_mode == "anchored" and model.gate_bias.requires_grad:
            loss = loss + anchor_weight * torch.mean((model.gate_bias - prescribed_bias) ** 2)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu())
        if (step + 1) % measure_every == 0:
            biases_now = model.gate_bias.detach().cpu().tolist()
            beta_trace.append(beta_estimator(
                _taus_from_gate_biases(biases_now),
                tail_fraction=tail_fraction,
                method=beta_estimator_method,
                tau_min=float(spectrum["tau_min"]),
                tau_max=float(spectrum["tau_max"]),
            ))

    with torch.no_grad():
        validation_loss = float(task_loss(seed + 20_000).detach().cpu())
        learned_gate_biases = model.gate_bias.detach().cpu().tolist()

    # --- Measure the three axes (late-training / quasi-stationary) ----------- #
    tau_gate = _taus_from_gate_biases(learned_gate_biases)
    lam_raw = _adamw_neuron_rates(optimizer, model.gate_bias, lr)
    raw_stats = gelr_effective_rates(np.asarray(tau_gate), lam_raw)
    if lambda_mode == "uniform":
        lam = np.ones_like(lam_raw)
    elif lambda_mode == "adamw":
        lam = lam_raw
    elif lambda_mode == "adamw_clipped":
        q = float(rnn_config.get("lambda_clip_quantile", 0.99))
        if not 0.5 < q < 1.0:
            raise ValueError("lambda_clip_quantile must lie in (0.5, 1)")
        lo = float(np.quantile(lam_raw, 1.0 - q))
        hi = float(np.quantile(lam_raw, q))
        lam = np.clip(lam_raw, lo, hi)
    else:
        raise ValueError("lambda_mode must be one of: uniform, adamw, adamw_clipped")
    gelr = gelr_effective_rates(np.asarray(tau_gate), lam)
    tau_gelr = gelr["tau_gelr"]

    beta_hat_gate = beta_estimator(
        tau_gate,
        tail_fraction=tail_fraction,
        method=beta_estimator_method,
        tau_min=float(spectrum["tau_min"]),
        tau_max=float(spectrum["tau_max"]),
    )
    beta_hat = beta_estimator(
        [float(t) for t in tau_gelr],
        tail_fraction=tail_fraction,
        method=beta_estimator_method,
        tau_min=float(spectrum["tau_min"]),
        tau_max=float(spectrum["tau_max"]),
    )

    # Quasi-stationarity: relative spread of the late beta-hat trace.
    recent = beta_trace[-stat_window:] if beta_trace else [beta_hat]
    beta_std = float(np.std(recent)) if len(recent) > 1 else 0.0
    beta_mean = float(np.mean(recent)) if recent else beta_hat
    quasi_stationary = bool(len(recent) >= 2 and beta_mean > 0 and beta_std / beta_mean < stat_tol)

    # Reach diagnostics under white-noise drive. The controlled diagonal-reservoir
    # baseline shows that linear memory capacity is rank-limited and does not
    # track spectral broadening; the primary front axis is therefore the
    # autocorrelation log-memory horizon, which scales as the theory's log-reach.
    mc_seq = int(rnn_config.get("mc_sequence_length", max(seq_len, 1024)))
    mc_max_delay = int(rnn_config.get("mc_max_delay", mc_seq // 3))
    mc_num_delays = int(rnn_config.get("mc_num_delays", 24))
    mc_washout = int(rnn_config.get("mc_washout", min(64, mc_seq // 8)))
    ac_max_lag = int(rnn_config.get("ac_max_lag", mc_max_delay))
    ac_threshold = float(rnn_config.get("ac_threshold", 1.0 / math.e))
    d_max = max(2, min(mc_max_delay, mc_seq // 3))  # leave room for train/test split
    delays = sorted({int(d) for d in np.round(np.geomspace(1, d_max, mc_num_delays)) if d >= 1})
    with torch.no_grad():
        gen = torch.Generator(device="cpu"); gen.manual_seed(seed + 30_000)
        x_mc = torch.randn(1, mc_seq, input_dim, generator=gen).to(device)
        states = wrapper.module.hidden_states(x_mc)[0].detach().cpu().numpy()  # (T, H)
    mc = memory_capacity(
        states=states, inputs=x_mc[0, :, 0].detach().cpu().numpy(),
        delays=delays, washout=mc_washout,
    )["memory_capacity"]
    ac_reach = autocorrelation_reach(
        states=states,
        washout=mc_washout,
        max_lag=ac_max_lag,
        threshold=ac_threshold,
    )

    gamma = float(theory["gamma"])
    fisher_information_hat = beta_hat ** (-gamma)
    reach_proxy = math.log(quantile(tau_gelr.tolist(), reach_q))
    gate_drift_l2 = math.sqrt(
        sum((a - b) ** 2 for a, b in zip(tau_gate, tau_initial)) / len(tau_initial)
    )
    gates = [gate_from_tau(t) for t in tau_gate]

    return RNNRunResult(
        beta_hat=beta_hat,
        beta_hat_gate=beta_hat_gate,
        reach=float(ac_reach["log_memory_horizon"]),
        memory_capacity=float(mc),
        ac_integrated_timescale=float(ac_reach["integrated_timescale"]),
        ac_log_memory_horizon=float(ac_reach["log_memory_horizon"]),
        reach_proxy=reach_proxy,
        fisher_information_hat=fisher_information_hat,
        fisher_stability_hat=1.0 / fisher_information_hat,
        tau_gelr=[float(t) for t in tau_gelr],
        lambda_min=gelr["lambda_min"],
        lambda_max=gelr["lambda_max"],
        lambda_ratio=gelr["lambda_ratio"],
        lambda_min_raw=raw_stats["lambda_min"],
        lambda_max_raw=raw_stats["lambda_max"],
        lambda_ratio_raw=raw_stats["lambda_ratio"],
        quasi_stationary=quasi_stationary,
        beta_hat_std=beta_std,
        initial_loss=initial_loss,
        final_loss=final_loss,
        validation_loss=validation_loss,
        gate_drift_l2=gate_drift_l2,
        min_tau=min(tau_gate), max_tau=max(tau_gate), mean_tau=sum(tau_gate) / len(tau_gate),
        min_gate=min(gates), max_gate=max(gates),
    )
