"""Shared gate drift--diffusion actuator and checkpoint tensor conversion.

The original decoupling campaign driver is retired; the paper's experiments
reuse these learner mechanics through ``rnn_command``.
"""

from __future__ import annotations

import math
from collections import deque
import numpy as np

from rstlib.experiments.emergent import _torch
from rstlib.core.mesoscopic_diagnostics import residual_increment_diagnostics


class _SaturatingLogRateActuator:
    """Post-AdamW restoring drift plus Gaussian diffusion in log gate rate.

    The drift has a stable bulk center and approaches ``+kappa_act`` in the
    far-left tail, matching the closure used by the characteristic equation.
    Clipping remains only a declared finite-support safeguard.
    """

    def __init__(self, model, eta_g: float, tau_min: float, tau_max: float,
                 seed: int, cfg: dict):
        self.model = model
        self.eta_g = float(eta_g)
        self.kappa_act = float(cfg["kappa_act"])
        self.zeta_star = float(cfg["zeta_star_act"])
        self.drift_width = float(cfg["drift_width_act"])
        self.dt = float(cfg["actuator_dt"])
        self.zeta_min = -math.log(float(tau_max))
        self.zeta_max = -math.log(float(tau_min))
        self.sample_interval = int(cfg["increment_sample_interval"])
        self.increment_snapshots = deque(
            maxlen=int(cfg["increment_max_snapshots"])
        )
        self.closure_beta_max = float(cfg["closure_beta_max"])
        self.generator = _torch().Generator(device="cpu")
        self.generator.manual_seed(int(seed))
        self.n_hits = 0
        self.n_values = 0
        self._zeta_pre_optimizer = None
        self.drift_abs_sum = 0.0
        self.diffusion_square_sum = 0.0
        self.optimizer_abs_sum = 0.0

    @staticmethod
    def _zeta_from_model(model):
        torch = _torch()
        gate = (model.gate_from_logit(model.gate_logit) if hasattr(model, "gate_from_logit")
                else torch.sigmoid(model.gate_logit))
        rate = -torch.log1p(-gate.clamp(max=1.0 - 1e-7))
        return torch.log(rate.clamp(min=1e-12))

    def pre_optimizer_step(self, _step: int) -> None:
        with _torch().no_grad():
            self._zeta_pre_optimizer = self._zeta_from_model(self.model).detach().clone()

    @property
    def current_zeta(self) -> np.ndarray:
        with _torch().no_grad():
            return (
                self._zeta_from_model(self.model)
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )

    def reset_diagnostics(self) -> None:
        """Start a fresh diagnostic window without resetting the actuator state."""
        self.n_hits = 0
        self.n_values = 0
        self._zeta_pre_optimizer = None
        self.drift_abs_sum = 0.0
        self.diffusion_square_sum = 0.0
        self.optimizer_abs_sum = 0.0
        self.increment_snapshots.clear()

    def __call__(self, step: int) -> None:
        torch = _torch()
        param = self.model.gate_logit
        noise = torch.randn(
            param.shape, generator=self.generator, dtype=param.dtype
        ).to(param.device)
        with torch.no_grad():
            zeta = self._zeta_from_model(self.model)
            if self._zeta_pre_optimizer is None:
                optimizer_increment = torch.zeros_like(zeta)
            else:
                optimizer_increment = zeta - self._zeta_pre_optimizer
            drift_increment = (
                -self.kappa_act
                * torch.tanh((zeta - self.zeta_star) / self.drift_width)
                * self.dt
            )
            diffusion_increment = math.sqrt(
                2.0 * self.eta_g * self.dt
            ) * noise
            proposed = zeta + drift_increment + diffusion_increment
            hits = (proposed < self.zeta_min) | (proposed > self.zeta_max)
            self.n_hits += int(hits.sum().detach().cpu())
            self.n_values += int(hits.numel())
            self.drift_abs_sum += float(drift_increment.abs().sum().detach().cpu())
            self.diffusion_square_sum += float(
                (diffusion_increment**2).sum().detach().cpu()
            )
            self.optimizer_abs_sum += float(
                optimizer_increment.abs().sum().detach().cpu()
            )
            if int(step) % self.sample_interval == 0:
                self.increment_snapshots.append(
                    optimizer_increment.detach().cpu().numpy().astype(float)
                )
            zeta = proposed.clamp(min=self.zeta_min, max=self.zeta_max)
            rate = torch.exp(zeta)
            gate = (-torch.expm1(-rate)).clamp(min=1e-7, max=1.0 - 1e-7)
            param.copy_(self.model.gate_logit_from_gate(gate)
                        if hasattr(self.model, "gate_logit_from_gate") else torch.logit(gate))
            self._zeta_pre_optimizer = None

    @property
    def boundary_hit_fraction(self) -> float:
        return float(self.n_hits / self.n_values) if self.n_values else 0.0

    @property
    def optimizer_increments(self) -> np.ndarray:
        if not self.increment_snapshots:
            return np.asarray([], dtype=float)
        return np.concatenate(list(self.increment_snapshots)).astype(float)

    def diagnostics(self, beta_hat: float) -> dict:
        values = max(1, self.n_values)
        result = residual_increment_diagnostics(
            self.optimizer_increments,
            beta_hat=float(beta_hat),
            kappa=self.kappa_act * self.dt,
            eta_g=self.eta_g * self.dt,
            beta_max=self.closure_beta_max,
        )
        result.update({
            "actuator_model": "saturating_drift_diffusion",
            "kappa_act": self.kappa_act,
            "zeta_star_act": self.zeta_star,
            "drift_width_act": self.drift_width,
            "actuator_dt": self.dt,
            "mean_abs_drift_increment": float(self.drift_abs_sum / values),
            "rms_diffusion_increment": float(
                math.sqrt(self.diffusion_square_sum / values)
            ),
            "mean_abs_optimizer_increment": float(self.optimizer_abs_sum / values),
        })
        return result


def _make_actuator(model, cfg: dict, eta_g: float, seed: int):
    return _SaturatingLogRateActuator(
        model,
        eta_g,
        float(cfg["tau_min"]),
        float(cfg["tau_max"]),
        seed,
        cfg,
    )


def _cpu_tree(value):
    torch = _torch()
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value
