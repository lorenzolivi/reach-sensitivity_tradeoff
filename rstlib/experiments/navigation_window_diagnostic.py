"""Paired warm-up and observation-window checks on a frozen driven network.

Each warm-up starts from zero. Its inputs are a suffix of the same canonical
history, followed by exactly the same scored inputs. Every fit pools one
time-averaged rate per input trajectory and neuron. This controls the estimator
while changing history length and then the length of the observed prefix.
It does not certify stationarity or reproduce the original reset-batch pooling.
"""
from __future__ import annotations

import hashlib
import math
import time

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments.navigation_matched_spectrum import fit_spectrum, spectrum_settings
from rstlib.experiments.navigation_spectrum_comparison import BETA_MARGIN, LOG_TAU_MARGIN


CONTRACT = "frozen_common_input_warmup_by_window_spectrum_check"
INPUT_NAMESPACE = 86100000


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _settings(settings, cfg):
    allowed = {"probe_seed", "trajectories", "warmup_steps", "window_steps",
               "chunk_steps", "checkpoint_chunks"}
    if set(settings) - allowed:
        raise ValueError(f"unknown window diagnostic settings: {sorted(set(settings)-allowed)}")
    result = {key: _integer(settings[key], key, 0 if key == "probe_seed" else 1)
              for key in ("probe_seed", "trajectories", "chunk_steps")}
    result["checkpoint_chunks"] = _integer(settings.get("checkpoint_chunks", 4), "checkpoint_chunks")
    for key, minimum in (("warmup_steps", 0), ("window_steps", 1)):
        values = settings.get(key)
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError(f"{key} must be a nonempty list")
        result[key] = [_integer(value, key, minimum) for value in values]
        if result[key] != sorted(set(result[key])):
            raise ValueError(f"{key} must be sorted and distinct")
    if len(result["warmup_steps"]) < 2 or len(result["window_steps"]) < 2:
        raise ValueError("warm-up and window comparisons each need at least two lengths")
    if result["trajectories"] < 2:
        raise ValueError("at least two independent input trajectories are required")
    base = cfg.get("shared", cfg)
    result.update(input_dim=_integer(base["input_dim"], "input_dim"),
                  input_namespace=INPUT_NAMESPACE, spectrum=spectrum_settings(base))
    return result


def canonical_inputs(recipe):
    """Return common FP32 history/body; no network seed or global RNG is used."""
    arrays = []
    for part, count in ((0, max(recipe["warmup_steps"])), (1, max(recipe["window_steps"]))):
        # One generator per trajectory makes replication count irrelevant to
        # existing trajectories. Extending a scored prefix preserves its bits.
        streams = []
        for trajectory in range(recipe["trajectories"]):
            rng = np.random.default_rng(np.random.SeedSequence(
                [recipe["probe_seed"], INPUT_NAMESPACE, trajectory, part]))
            streams.append(rng.standard_normal((count, recipe["input_dim"])).astype(np.float32))
        arrays.append(np.stack(streams, axis=1))
    return tuple(arrays)


def _sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _advance(model, hidden, values, *, scored):
    """Exact trained DiagGate state map; accumulate rates without tangents."""
    from rstlib.experiments import rnn_navigation as navigation
    torch = navigation.shared._torch()
    inputs = torch.from_numpy(values).to(device=hidden.device, dtype=hidden.dtype)
    sums = torch.zeros_like(hidden, dtype=torch.float64) if scored else None
    with torch.no_grad():
        for current in inputs:
            logits = current @ model.w_gate.T + hidden @ model.u_gate.T + model.gate_logit
            if hasattr(model, "gate_from_logit"):
                gate = model.gate_from_logit(logits)
            else:
                floor = float(getattr(model, "gate_floor", 0.))
                gate = floor + (1 - floor) * torch.sigmoid(logits)
            proposal = torch.tanh(current @ model.w_in.T + hidden @ model.w_rec.T + model.bias)
            hidden = (1 - gate) * hidden + gate * proposal
            if scored:
                # No clipping: a zero/one/nonfinite realized gate is retained as
                # a numerical failure, not repaired into a usable spectrum.
                sums += -torch.log1p(-gate.double())
        if not bool(torch.isfinite(hidden).all().item()):
            raise FloatingPointError("nonfinite driven hidden state")
        if scored and (not bool(torch.isfinite(sums).all().item()) or bool((sums <= 0).any().item())):
            raise FloatingPointError("nonfinite or nonpositive driven gate rates")
    return hidden, None if sums is None else sums.cpu().numpy()


def _spectrum(rate_sums, steps, recipe, warmup):
    tau = steps / np.asarray(rate_sums, dtype=np.float64)
    if not np.isfinite(tau).all() or np.any(tau <= 0):
        raise FloatingPointError("nonfinite or nonpositive driven time scales")
    fit = fit_spectrum(tau, recipe["spectrum"])
    trajectories = []
    for index, row in enumerate(tau):
        local_fit = fit_spectrum(row, recipe["spectrum"])
        trajectories.append(dict(trajectory=index, beta_hat=local_fit["beta_hat"],
            numerical_resolved=local_fit["numerical_resolved"],
            family_adequate=local_fit["family_adequate"],
            tau_max=float(row.max()), tau_q99=float(np.quantile(row, .99, method="linear"))))
    report = dict(warmup_steps=warmup, window_steps=steps, pooled_fit=fit,
        tau_max=float(tau.max()), tau_q99=float(np.quantile(tau, .99, method="linear")),
        trajectories=trajectories, trajectory_count=len(tau), neuron_count=tau.shape[1],
        pooling="input_trajectory_by_neuron_time_constants_after_per_trajectory_time_average",
        rate_convention="float64_mean_negative_log1p_negative_realized_gate",
        quantile_method="linear")
    return report, tau


def _contrast(first, second, kind):
    out = dict(kind=kind, first_warmup_steps=first["warmup_steps"],
        second_warmup_steps=second["warmup_steps"], first_window_steps=first["window_steps"],
        second_window_steps=second["window_steps"], direction="second_minus_first",
        differences={})
    for coordinate, margin in (("beta", BETA_MARGIN), ("log_tau_max", LOG_TAU_MARGIN),
                                ("log_tau_q99", LOG_TAU_MARGIN)):
        if coordinate == "beta":
            a, b = first["pooled_fit"], second["pooled_fit"]
            value = (b["beta_hat"] - a["beta_hat"] if a["numerical_resolved"] and b["numerical_resolved"] else None)
        else:
            key = coordinate.removeprefix("log_")
            value = math.log(second[key] / first[key])
        out["differences"][coordinate] = dict(difference=value, absolute_margin=margin,
            within_declared_margin=None if value is None else bool(abs(value) <= margin))
    paired = []
    for a, b in zip(first["trajectories"], second["trajectories"]):
        beta = b["beta_hat"] - a["beta_hat"] if a["numerical_resolved"] and b["numerical_resolved"] else None
        paired.append(dict(trajectory=a["trajectory"], beta_difference=beta,
            log_tau_max_difference=math.log(b["tau_max"] / a["tau_max"]),
            log_tau_q99_difference=math.log(b["tau_q99"] / a["tau_q99"])))
    out["paired_input_trajectory_differences"] = paired
    return out


def _report(rows, recipe, fingerprint, provenance):
    indexed = {(r["warmup_steps"], r["window_steps"]): r for r in rows}
    first_warmup, first_window = recipe["warmup_steps"][0], recipe["window_steps"][0]
    contrasts = [_contrast(indexed[(first_warmup, window)], indexed[(warmup, window)], "paired_warmup")
                 for warmup in recipe["warmup_steps"][1:] for window in recipe["window_steps"]]
    contrasts += [_contrast(indexed[(warmup, first_window)], indexed[(warmup, window)], "nested_window")
                  for warmup in recipe["warmup_steps"] for window in recipe["window_steps"][1:]]
    return dict(contract=CONTRACT, status="measured", settings=recipe,
        model_sha256=fingerprint, model_sha256_after=fingerprint, optimizer_updates=0,
        inputs=provenance, spectra=rows, contrasts=contrasts,
        interpretation="paired descriptive warm-up and observation-length sensitivity; no automatic protocol change",
        uncertainty_scope="input trajectories at one frozen checkpoint; nested windows and warm-ups are paired, not independent network replicates",
        estimator_scope="identical pooling within this check; not an exact reproduction of the archived reset-batch estimator",
        causal_scope="history-length effects at fixed scored inputs and pooling are measured; no claim that burn-in solely explains the archived reset-versus-long-drive difference, or that the long window is stationary")


def run_window_diagnostic(state, cfg, settings, job):
    """Run or resume one checkpoint's compressed, forward-only measurement."""
    from rstlib.experiments import rnn_navigation as navigation
    torch = navigation.shared._torch()
    model = state["model"]
    recipe = _settings(settings, cfg)
    fingerprint = navigation.model_fingerprint(model)
    identity = dict(contract=CONTRACT, settings=recipe, model_sha256=fingerprint,
                    model_dtype=str(next(model.parameters()).dtype))
    digest = hashlib.sha256(storage._canonical(identity)).hexdigest()
    if job.state.get("identity_hash", digest) != digest:
        raise storage.IdentityMismatch("window diagnostic identity differs on resume")
    job.state.setdefault("identity_hash", digest)
    if "result" in job.state:
        return job.state["result"]
    history, body = canonical_inputs(recipe)
    provenance = dict(history_sha256=_sha(history), scored_input_sha256=_sha(body),
        history_suffix_sha256={str(w): _sha(history[-w:] if w else history[:0]) for w in recipe["warmup_steps"]},
        scored_prefix_sha256={str(w): _sha(body[:w]) for w in recipe["window_steps"]},
        pairing="identical scored Gaussian input suffix across warm-ups; histories share their last short-warmup steps",
        input_rng="independent probe_seed, fixed namespace, trajectory, history/body role; excludes network seed")
    work = job.state.setdefault("window", dict(warmup_index=0, phase="warmup", cursor=0,
        hidden=None, rate_sums=None, spectra=[]))
    pending = 0
    last_message = time.monotonic()
    param = next(model.parameters())
    try:
        while work["warmup_index"] < len(recipe["warmup_steps"]):
            warmup = recipe["warmup_steps"][work["warmup_index"]]
            hidden = (torch.zeros(recipe["trajectories"], model.hidden_size, dtype=param.dtype, device=param.device)
                      if work["hidden"] is None else torch.from_numpy(work["hidden"]).to(param.device))
            if work["phase"] == "warmup":
                values = history[-warmup:] if warmup else history[:0]
                while work["cursor"] < warmup:
                    end = min(warmup, work["cursor"] + recipe["chunk_steps"])
                    hidden, _ = _advance(model, hidden, values[work["cursor"]:end], scored=False)
                    work.update(cursor=end, hidden=hidden.cpu().numpy())
                    pending += 1
                    if pending >= recipe["checkpoint_chunks"]:
                        job.commit(); pending = 0
                    if time.monotonic() - last_message >= 30:
                        print(f"spectrum warmup={warmup} phase=warmup steps={end}/{warmup}", flush=True)
                        last_message = time.monotonic()
                work.update(phase="score", cursor=0, hidden=hidden.cpu().numpy(),
                            rate_sums=np.zeros((recipe["trajectories"], model.hidden_size), dtype=np.float64))
                job.commit(); pending = 0
            maximum = max(recipe["window_steps"])
            while work["cursor"] < maximum:
                boundary = next(w for w in recipe["window_steps"] if w > work["cursor"])
                end = min(boundary, work["cursor"] + recipe["chunk_steps"])
                hidden, sums = _advance(model, hidden, body[work["cursor"]:end], scored=True)
                work["rate_sums"] += sums
                work.update(cursor=end, hidden=hidden.cpu().numpy())
                pending += 1
                if end == boundary:
                    row, tau = _spectrum(work["rate_sums"], end, recipe, warmup)
                    name = f"warmup-{warmup}_window-{end}.npz"
                    job.save_npz(name, rate_sums=work["rate_sums"], tau_by_trajectory=tau,
                                 warmup_steps=np.asarray(warmup), window_steps=np.asarray(end),
                                 model_sha256=np.asarray(fingerprint))
                    row["raw_file"] = name
                    work["spectra"].append(row)
                    job.commit(); pending = 0
                elif pending >= recipe["checkpoint_chunks"]:
                    job.commit(); pending = 0
                if time.monotonic() - last_message >= 30:
                    print(f"spectrum warmup={warmup} phase=score steps={end}/{maximum}", flush=True)
                    last_message = time.monotonic()
            work.update(warmup_index=work["warmup_index"] + 1, phase="warmup", cursor=0,
                        hidden=None, rate_sums=None)
            job.commit(); pending = 0
        result = _report(work["spectra"], recipe, fingerprint, provenance)
    except FloatingPointError as error:
        # Numerical failures are durable terminal outcomes. Interruptions and
        # I/O failures propagate so the last verified checkpoint can be resumed.
        job.save_npz("numerical_failure.npz",
                     hidden=np.asarray(work["hidden"]) if work["hidden"] is not None else np.empty(0),
                     rate_sums=np.asarray(work["rate_sums"]) if work["rate_sums"] is not None else np.empty(0),
                     reason=np.asarray(str(error)))
        result = dict(contract=CONTRACT, status="numerical_failure", reason=str(error),
            settings=recipe, model_sha256=fingerprint, optimizer_updates=0,
            spectra=work["spectra"], inputs=provenance,
            failure_position=dict(warmup_index=work["warmup_index"], phase=work["phase"], cursor=work["cursor"]))
    if navigation.model_fingerprint(model) != fingerprint:
        raise RuntimeError("window diagnostic mutated frozen model weights")
    job.state["result"] = result
    job.commit()
    return result
