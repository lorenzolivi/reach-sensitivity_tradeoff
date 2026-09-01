"""Model-specific diagnostics for the unified controlled-RNN experiment."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rstlib.experiments.emergent import _torch


def conditional_diag_gate_lyapunov(
    model: Any,
    cfg: dict,
    *,
    seed: int,
) -> dict:
    """Estimate the conditional maximum Lyapunov exponent by Benettin steps.

    The trained network and input realization are held fixed.  Tangent vectors
    propagate through the exact one-step hidden-state Jacobian of

    ``h' = (1-s) h + s tanh(W_h x + U_h h + b_h)``

    with the state-dependent gate ``s = sigmoid(W_s x + U_s h + b_s)``.
    Thus both the candidate and gate derivatives enter the tangent dynamics.
    The reported exponent is conditional on the declared stochastic input law;
    it is not an autonomous-system exponent.
    """
    torch = _torch()
    device = model.gate_logit.device
    trajectories = int(cfg.get("lyapunov_trajectories", 4))
    steps = int(cfg.get("lyapunov_steps", 1024))
    washout = int(cfg.get("lyapunov_washout", max(32, steps // 8)))
    stride = int(cfg.get("lyapunov_convergence_stride", max(16, steps // 16)))
    if trajectories < 2:
        raise ValueError("lyapunov_trajectories must be at least two")
    if not 0 <= washout < steps:
        raise ValueError("lyapunov_washout must lie in [0, lyapunov_steps)")

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    x = torch.randn(
        trajectories,
        steps,
        int(model.input_dim),
        generator=generator,
        dtype=model.gate_logit.dtype,
    ).to(device)
    tangent = torch.randn(
        trajectories,
        int(model.hidden_size),
        generator=generator,
        dtype=model.gate_logit.dtype,
    ).to(device)
    tangent = tangent / torch.linalg.vector_norm(tangent, dim=1, keepdim=True).clamp_min(1e-30)
    hidden = torch.zeros(
        trajectories,
        int(model.hidden_size),
        device=device,
        dtype=model.gate_logit.dtype,
    )
    sums = torch.zeros(trajectories, device=device, dtype=torch.float64)
    counts = 0
    convergence_steps: list[int] = []
    convergence_means: list[float] = []

    with torch.no_grad():
        for step in range(steps):
            current = x[:, step, :]
            gate = torch.sigmoid(
                current @ model.w_gate.T
                + hidden @ model.u_gate.T
                + model.gate_logit
            )
            proposal = torch.tanh(
                current @ model.w_in.T
                + hidden @ model.w_rec.T
                + model.bias
            )
            candidate_push = tangent @ model.w_rec.T
            gate_push = tangent @ model.u_gate.T
            propagated = (
                (1.0 - gate) * tangent
                + gate * (1.0 - proposal * proposal) * candidate_push
                + (proposal - hidden) * gate * (1.0 - gate) * gate_push
            )
            norm = torch.linalg.vector_norm(propagated, dim=1).clamp_min(1e-30)
            tangent = propagated / norm[:, None]
            hidden = (1.0 - gate) * hidden + gate * proposal
            if step >= washout:
                sums += torch.log(norm).to(torch.float64)
                counts += 1
                if counts % stride == 0 or step + 1 == steps:
                    current_exponents = sums / counts
                    convergence_steps.append(counts)
                    convergence_means.append(float(current_exponents.mean().cpu()))

    exponents = (sums / max(1, counts)).detach().cpu().numpy().astype(float)
    mean = float(np.mean(exponents))
    standard_error = (
        float(np.std(exponents, ddof=1) / math.sqrt(exponents.size))
        if exponents.size > 1 else float("nan")
    )
    convergence_change = (
        float(abs(convergence_means[-1] - convergence_means[len(convergence_means) // 2]))
        if len(convergence_means) >= 3 else float("inf")
    )
    tolerance = float(cfg.get("lyapunov_convergence_tol", 0.02))
    return {
        "exponent": mean,
        "standard_error": standard_error,
        "trajectory_exponents": exponents,
        "convergence_steps": np.asarray(convergence_steps, dtype=int),
        "convergence_means": np.asarray(convergence_means, dtype=float),
        "convergence_change": convergence_change,
        "converged": bool(math.isfinite(mean) and convergence_change <= tolerance),
        "input_convention": "conditional_iid_standard_normal",
        "jacobian": "exact_trained_diag_gate_hidden_state_jacobian",
        "renormalization": "every_step",
    }
