"""Controlled-spectrum RNN validation for the reach--sensitivity front.

This is the causal controlled-spectrum experiment. Unlike ``emergent_rnn``, beta is not
left to a weak black-box knob. For each target beta we construct a realistic
multi-gate RNN whose gate time-scale population has that prescribed exponent,
train it with AdamW on the same horizon-task family, and then measure the
realized beta and learnability horizon.

The experiment is controlled but not fake:

  - the RNN is trained end-to-end with AdamW;
  - the gates remain trainable;
  - an optional anchor keeps the spectrum near the target so the front coordinate
    is identifiable;
  - the learned/realized beta is always measured after training.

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

from rstlib.forced_spectrum import beta_estimator, gate_biases_from_quantiles, matched_quantiles
from rstlib.io_utils import save_arrays, write_csv, write_json
from rstlib.learnability import effective_rank, horizon_inv_beta_slope, horizon_logN_slope, kappa_alpha
from rstlib.measurement import fisher_information_kl, fit_gamma, gelr_effective_rates
from rstlib.emergent import _make_delay_batch, _select_device, _torch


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
        "gate_mode": str(rnn.get("gate_mode", "anchored")),
        "anchor_weight": float(rnn.get("anchor_weight", 0.3)),
        "lambda_mode": str(rnn.get("lambda_mode", "uniform")),
        "lambda_clip_quantile": float(rnn.get("lambda_clip_quantile", 0.99)),
        "beta_estimator": str(rnn.get("beta_estimator", "truncated_mle")),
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
        "controlled_gamma": 2.0,
        "alpha_jump": float(theory.get("alpha_jump", 1.5)),
        "device": str(rnn.get("device", "auto")),
        "num_threads": int(rnn.get("num_threads", 1)),
        "seed": int(prof.get("seed", 0)),
    }
    defaults.update(config.get("controlled", {}))
    return defaults


def _build_controlled_rnn(
    *,
    input_dim: int,
    hidden_size: int,
    gate_biases: list[float],
    recurrent_scale: float,
    gate_mode: str,
    device: Any,
    seed: int,
):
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
            self.gate_logit = torch.nn.Parameter(torch.tensor(gate_biases, dtype=torch.float32))
            if gate_mode == "frozen":
                self.gate_logit.requires_grad_(False)
            self.readout = torch.nn.Linear(hidden_size, 1)

        def _roll(self, x, collect_states: bool):
            batch, steps, _ = x.shape
            h = torch.zeros(batch, self.w_rec.shape[0], device=x.device)
            gate = torch.sigmoid(self.gate_logit)
            outs, states = [], []
            for t in range(steps):
                proposal = torch.tanh(x[:, t, :] @ self.w_in.T + h @ self.w_rec.T + self.bias)
                h = (1.0 - gate) * h + gate * proposal
                (states if collect_states else outs).append(h if collect_states else self.readout(h))
            return torch.stack(states if collect_states else outs, dim=1)

        def forward(self, x):
            return self._roll(x, collect_states=False)

        def hidden_states(self, x):
            return self._roll(x, collect_states=True)

    return _Module().to(device)


def _taus_from_gate_logits(gate_logits: np.ndarray) -> np.ndarray:
    s = 1.0 / (1.0 + np.exp(-np.asarray(gate_logits, dtype=float)))
    s = np.clip(s, 1e-12, 1.0 - 1e-12)
    return -1.0 / np.log(1.0 - s)


def _adamw_neuron_rates(optimizer, param, lr: float, eps: float = 1e-8) -> np.ndarray:
    torch = _torch()
    state = optimizer.state.get(param, {})
    v = state.get("exp_avg_sq")
    if v is None:
        return np.full(param.shape[0], lr, dtype=float)
    with torch.no_grad():
        rate = lr / (torch.sqrt(v) + eps)
    return rate.detach().cpu().numpy().astype(float)


def _gelr_beta(model, optimizer, lr: float, cfg: dict) -> tuple[float, dict]:
    tau_gate = _taus_from_gate_logits(model.gate_logit.detach().cpu().numpy())
    lam_raw = _adamw_neuron_rates(optimizer, model.gate_logit, lr)
    mode = str(cfg["lambda_mode"])
    if mode == "uniform":
        lam = np.ones_like(lam_raw)
    elif mode == "adamw":
        lam = lam_raw
    elif mode == "adamw_clipped":
        q = float(cfg["lambda_clip_quantile"])
        lam = np.clip(lam_raw, np.quantile(lam_raw, 1.0 - q), np.quantile(lam_raw, q))
    else:
        raise ValueError("lambda_mode must be one of: uniform, adamw, adamw_clipped")
    raw = gelr_effective_rates(tau_gate, lam_raw)
    gelr = gelr_effective_rates(tau_gate, lam)
    tau_gelr = np.asarray(gelr["tau_gelr"], dtype=float)
    beta_hat = beta_estimator(
        tau_gelr.tolist(),
        tail_fraction=float(cfg["tail_fraction"]),
        method=str(cfg["beta_estimator"]),
        tau_min=float(cfg["tau_min"]),
        tau_max=float(cfg["tau_max"]),
    )
    beta_gate = beta_estimator(
        tau_gate.tolist(),
        tail_fraction=float(cfg["tail_fraction"]),
        method=str(cfg["beta_estimator"]),
        tau_min=float(cfg["tau_min"]),
        tau_max=float(cfg["tau_max"]),
    )
    return float(beta_hat), {
        "beta_hat_gate": float(beta_gate),
        "tau_gate": tau_gate,
        "tau_gelr": tau_gelr,
        "lambda_ratio": float(gelr["lambda_ratio"]),
        "lambda_ratio_raw": float(raw["lambda_ratio"]),
    }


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
            loss = loss + float(cfg["anchor_weight"]) * torch.mean((model.gate_logit - anchor_biases) ** 2)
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


@dataclass
class ControlledPoint:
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
    base_task_learned: bool
    beta_stationary: bool
    beta_stationarity_rel_span: float
    task_beta_mean: float = float("nan")
    task_beta_std: float = float("nan")
    beta_drift: float = float("nan")
    tau_gelr: list[float] = field(default_factory=list)
    beta_trace: list[float] = field(default_factory=list)
    horizon_by_budget: dict = field(default_factory=dict)
    horizon_curve: list[dict] = field(default_factory=list)


def _run_point(cfg: dict, beta_target: float, quantiles: list[float], seed: int) -> ControlledPoint:
    torch = _torch()
    device = _select_device(str(cfg["device"]))
    if device.type == "cpu":
        torch.set_num_threads(int(cfg["num_threads"]))

    taus, _, biases = gate_biases_from_quantiles(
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
            b, _ = _gelr_beta(model, optimizer, lr, cfg)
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
    for bi, n_budget in enumerate(budgets):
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
            b_task, _ = _gelr_beta(m, opt, lr, cfg)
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

    gamma = float(cfg["controlled_gamma"])
    return ControlledPoint(
        beta_target=float(beta_target),
        beta_hat=float(beta_hat),
        beta_hat_gate=float(info["beta_hat_gate"]),
        beta_error=float(abs(beta_hat - beta_target)),
        fisher_stability=float(beta_hat ** gamma),
        fisher_information=float(beta_hat ** (-gamma)),
        lambda_ratio=float(info["lambda_ratio"]),
        lambda_ratio_raw=float(info["lambda_ratio_raw"]),
        effective_rank=float(rank),
        horizon_h_n=float(h_primary),
        log_horizon=float(horizon_by_budget[budgets[0]]),
        base_final_loss=float(base_final),
        base_task_learned=bool(base_final < 0.5),
        beta_stationary=stationary,
        beta_stationarity_rel_span=rel_span,
        task_beta_mean=task_beta_mean,
        task_beta_std=task_beta_std,
        beta_drift=beta_drift,
        tau_gelr=[float(t) for t in info["tau_gelr"]],
        beta_trace=[float(b) for b in beta_trace],
        horizon_by_budget={int(k): float(v) for k, v in horizon_by_budget.items()},
        horizon_curve=horizon_curve,
    )


def _valid(p: ControlledPoint, cfg: dict) -> bool:
    lag_ceiling = min(int(cfg["lag_max"]), int(cfg["sequence_length"]) - 1)
    return bool(
        0.0 < p.beta_hat < 1.0
        and p.base_task_learned
        and p.beta_stationary
        and p.horizon_h_n > float(cfg["lag_min"])
        and p.horizon_h_n < 0.98 * float(lag_ceiling)
        and p.effective_rank >= float(cfg["min_effective_rank"])
        and p.beta_error <= float(cfg["beta_error_tol"])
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
    expected_front = -1.0 / float(cfg["controlled_gamma"])
    front_fraction = (
        float(front_slope / expected_front)
        if front_slope is not None and expected_front != 0.0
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
    }


def run(config: dict, output_dir: Path) -> dict:
    cfg = _controlled_cfg(config)
    beta_targets = _linspace(float(cfg["beta_min"]), float(cfg["beta_max"]), int(cfg["num_beta"]))
    quantiles = matched_quantiles(int(cfg["hidden_size"]))
    base_seed = int(cfg["seed"])
    points = [_run_point(cfg, beta, quantiles, base_seed + i * 101) for i, beta in enumerate(beta_targets)]
    points.sort(key=lambda p: p.beta_hat)
    valid = [p for p in points if _valid(p, cfg)]

    betas = [p.beta_hat for p in valid]
    log_h = [p.log_horizon for p in valid]
    ka = kappa_alpha(float(cfg["alpha_jump"]))
    primary_n = int(cfg["sample_budget_n"])
    inv_beta_slope = horizon_inv_beta_slope(betas, log_h) if len(valid) >= 2 else None
    predicted_inv_beta_slope = math.log(primary_n) / ka
    front_slope = _loglog_slope([p.fisher_stability for p in valid], [p.horizon_h_n for p in valid]) if len(valid) >= 2 else None
    evidence = _horizon_evidence_diagnostics(
        valid=valid,
        cfg=cfg,
        inv_beta_slope=inv_beta_slope,
        predicted_inv_beta_slope=predicted_inv_beta_slope,
        front_slope=front_slope,
    )

    gamma_kl_raw = None
    if len(valid) >= 3:
        bmid, fish = [], []
        for a, b in zip(valid[:-1], valid[1:]):
            try:
                f = fisher_information_kl(a.tau_gelr, b.tau_gelr, a.beta_hat, b.beta_hat)
            except ValueError:
                continue
            if f > 0:
                bmid.append(0.5 * (a.beta_hat + b.beta_hat))
                fish.append(f)
        if len(bmid) >= 2:
            gamma_kl_raw = fit_gamma(bmid, fish)
    beta_span = (valid[-1].beta_hat - valid[0].beta_hat) if len(valid) >= 2 else 0.0
    gamma_kl_valid = bool(gamma_kl_raw is not None and gamma_kl_raw > 0 and beta_span >= 0.25)

    logn_rows = []
    for p in points:
        bs = sorted(p.horizon_by_budget)
        if len(bs) >= 2:
            logn_rows.append({
                "beta_hat": p.beta_hat,
                "beta_target": p.beta_target,
                "valid_front_point": _valid(p, cfg),
                "logN_slope": horizon_logN_slope(bs, [p.horizon_by_budget[b] for b in bs]),
                "predicted_logN_slope": 1.0 / (ka * p.beta_hat) if p.beta_hat > 0 else None,
            })

    rows = [{
        "beta_target": p.beta_target,
        "beta_hat": p.beta_hat,
        "beta_hat_gate": p.beta_hat_gate,
        "beta_error": p.beta_error,
        "fisher_stability": p.fisher_stability,
        "fisher_information": p.fisher_information,
        "lambda_ratio": p.lambda_ratio,
        "lambda_ratio_raw": p.lambda_ratio_raw,
        "effective_rank": p.effective_rank,
        "horizon_h_n": p.horizon_h_n,
        "log_horizon": p.log_horizon,
        "base_final_loss": p.base_final_loss,
        "task_type": str(cfg.get("task_type", "linear_copy")),
        "base_task_learned": int(p.base_task_learned),
        "beta_stationary": int(p.beta_stationary),
        "beta_stationarity_rel_span": p.beta_stationarity_rel_span,
        "task_beta_mean": p.task_beta_mean,
        "task_beta_std": p.task_beta_std,
        "beta_drift": p.beta_drift,
        "valid_front_point": int(_valid(p, cfg)),
    } for p in points]
    write_csv(output_dir / "controlled_front.csv", rows)
    curve_rows = []
    for p in points:
        for row in p.horizon_curve:
            curve_rows.append({
                **row,
                "beta_hat": p.beta_hat,
                "valid_front_point": int(_valid(p, cfg)),
            })
    write_csv(output_dir / "controlled_horizon_curve.csv", curve_rows)
    save_arrays(
        output_dir / "controlled_spectra.npz",
        **{f"tau_gelr_{i}": np.asarray(p.tau_gelr) for i, p in enumerate(points)},
        **{f"beta_trace_{i}": np.asarray(p.beta_trace) for i, p in enumerate(points)},
    )

    summary = {
        "experiment": "controlled_rnn",
        "num_points": len(points),
        "num_valid_front_points": len(valid),
        "beta_target_range": [beta_targets[0], beta_targets[-1]] if beta_targets else None,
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
        "task_type": str(cfg.get("task_type", "linear_copy")),
        "kappa_alpha": ka,
        "controlled_gamma": float(cfg["controlled_gamma"]),
        "primary_sample_budget_N": primary_n,
        "inv_beta_horizon_slope": inv_beta_slope,
        "predicted_inv_beta_horizon_slope": predicted_inv_beta_slope,
        "reach_fisher_front_slope": front_slope,
        "predicted_reach_fisher_front_slope": -1.0 / float(cfg["controlled_gamma"]),
        **evidence,
        "logN_horizon_slopes": logn_rows,
        "gamma_kl_across_spectra": gamma_kl_raw if gamma_kl_valid else None,
        "gamma_kl_raw": gamma_kl_raw,
        "gamma_kl_status": "valid" if gamma_kl_valid else "diagnostic only; needs positive fit and wider beta span",
        "validity_gate": (
            "0 < beta_hat < 1, base_task_learned, beta_stationary, horizon interior "
            "(not floor or ceiling), effective_rank >= min_effective_rank, "
            "|beta_hat-beta_target| <= beta_error_tol"
        ),
        "note": (
            "Controlled-spectrum RNN: beta is targeted by the gate timescale spectrum, "
            "but the RNN is trained with AdamW and beta is measured after training. This "
            "is the causal/front-position validation; emergent_rnn is the ecological "
            "free-gate version."
        ),
    }
    write_json(output_dir / "summary.json", summary)
    return {
        "num_points": len(points),
        "num_valid_front_points": len(valid),
        "beta_hat_range": summary["beta_hat_range"],
        "reach_fisher_front_slope": front_slope,
        "predicted_reach_fisher_front_slope": summary["predicted_reach_fisher_front_slope"],
    }
