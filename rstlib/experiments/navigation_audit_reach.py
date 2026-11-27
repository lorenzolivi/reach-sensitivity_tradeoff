"""Resumable, forward-only reach measurements of saved navigation origins.

The retained-readout audit reproduces the original stream prefixes and extends
only evaluation.  A separate refined-grid audit explicitly changes the target
history/warmup and fits the same fixed-N ridge readout on stream zero.  No learner
or actuator update is performed here.  Independent test streams, rather than
correlated time rows, are the units of the conditional precision estimate.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from rstlib.core.navigation_observations import summarize_scores

from rstlib.core.rnn_reach import (
    kernel_horizon, kernel_input_stream, kernel_reference_variances,
)
from rstlib.experiments import rnn_command as shared


CONTRACT = "saved_origin_conditional_reach_measurement_audit"


def _finite(value, label):
    if not np.isfinite(value).all():
        raise FloatingPointError(f"nonfinite {label}")
    return value


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _history(seed, stream, input_dim, original_steps, requested_steps):
    """Prepend a separately seeded extension; never shift the original suffix."""
    original, _ = kernel_input_stream(seed, stream, input_dim, original_steps, 1)
    extra = requested_steps - original_steps
    if extra < 0:
        raise ValueError("audit history cannot shorten the original history")
    if not extra:
        return original
    rng = np.random.default_rng(np.random.SeedSequence(
        [int(seed), 74000000, int(stream), 2]))
    prefix = rng.standard_normal((extra, input_dim)).astype(np.float32)
    return np.concatenate([prefix, original])


def _body_rng(seed, stream):
    return np.random.default_rng(np.random.SeedSequence(
        [int(seed), 74000000, int(stream), 1]))


def _targets(values, taus, initial):
    """The original causal recurrence, including its carried filter state."""
    u = np.tanh(np.asarray(values[:, 0], dtype=float))
    retention = np.exp(-1 / np.asarray(taus, dtype=float))
    out = np.empty((len(u), len(taus)), dtype=float)
    final = np.asarray(initial, dtype=float).copy()
    for j, a in enumerate(retention):
        out[:, j], _ = lfilter([1 - a], [1, -a], u, zi=[a * final[j]])
        if len(u):
            final[j] = out[-1, j]
    _finite(out, "kernel targets")
    return out, final


def _features(state, values, hidden, *, keep=True):
    torch = shared._torch()
    model = state["model"]
    try:
        dtype = next(model.parameters()).dtype
    except (AttributeError, StopIteration):
        dtype = torch.float32
    x = torch.from_numpy(values).to(device=state["device"], dtype=dtype)[None]
    initial = (None if hidden is None else
               torch.from_numpy(hidden).to(device=state["device"], dtype=dtype))
    with torch.no_grad():
        states, carry = model.hidden_states(x, initial_state=initial, return_state=True)
    if not bool(torch.isfinite(states).all().item()):
        raise FloatingPointError("nonfinite frozen-network states")
    next_hidden = carry.detach().cpu().numpy()
    _finite(next_hidden, "frozen-network carry")
    if not keep:
        return None, next_hidden
    features = states[0].detach().cpu().numpy().astype(float)
    return np.c_[features, np.ones(len(features))], next_hidden




def _recipe(cfg, settings):
    if cfg.get("kernel_fit_replicates", 1) != 1:
        raise ValueError("legacy reach audit requires a single-fit archive; multi-fit navigation recipes need an explicitly matched audit")
    mode = settings.get("mode", "retained_readout")
    if mode not in ("retained_readout", "refined_grid"):
        raise ValueError("reach audit mode must be retained_readout or refined_grid")
    original_taus = [float(x) for x in cfg["kernel_taus"]]
    taus = original_taus if mode == "retained_readout" else [float(x) for x in settings["taus"]]
    if (len(taus) < 2 or not np.isfinite(taus).all() or min(taus) <= 0
            or any(a >= b for a, b in zip(taus, taus[1:]))):
        raise ValueError("audit taus must be positive, finite and strictly increasing")
    if mode == "retained_readout" and "taus" in settings and list(settings["taus"]) != taus:
        raise ValueError("retained readout must retain all original time constants")
    original_warmup = math.ceil(cfg["task_design"]["burnin_input_steps"]
                               + cfg["kernel_warmup_times"] * max(original_taus))
    original_history = _integer(cfg["kernel_history_steps"], "original history")
    if original_history < original_warmup:
        raise ValueError("original target history does not cover its warmup")
    original_samples = _integer(cfg["kernel_test_samples"], "original test samples")
    warmup = (original_warmup if mode == "retained_readout" else
              math.ceil(cfg["task_design"]["burnin_input_steps"]
                        + cfg["kernel_warmup_times"] * max(taus)))
    history = max(original_history, warmup)
    # Overrides must be explicit; retained readout comparison isolates test time.
    if mode == "retained_readout" and any(key in settings for key in ("warmup_input_steps", "history_steps")):
        if (settings.get("warmup_input_steps", warmup) != warmup
                or settings.get("history_steps", history) != history):
            raise ValueError("retained readout must retain original warmup and target history")
    warmup = _integer(settings.get("warmup_input_steps", warmup), "warmup_input_steps")
    history = _integer(settings.get("history_steps", history), "history_steps")
    if history < max(warmup, original_history):
        raise ValueError("audit target history must cover warmup and preserve the original suffix")
    primary_tau = float(settings.get("primary_tau", 3000.0))
    if primary_tau not in taus:
        raise ValueError("primary_tau must be present in audit taus")
    samples = _integer(settings.get("test_samples", original_samples * (2 if mode == "retained_readout" else 1)), "test_samples", 4)
    if mode == "retained_readout" and samples < original_samples:
        raise ValueError("retained-readout audit must include the entire original test prefix")
    return dict(mode=mode, taus=taus, original_taus=original_taus,
        primary_tau=primary_tau, test_samples=samples,
        test_replicates=_integer(settings.get("test_replicates", cfg["kernel_test_replicates"]), "test_replicates", 2),
        chunk_steps=_integer(settings.get("chunk_steps", cfg["kernel_chunk_steps"]), "chunk_steps"),
        train_samples=_integer(cfg["kernel_train_samples"], "train_samples", 4),
        ridge=float(cfg["kernel_ridge"] if "kernel_ridge" in cfg else cfg["readout_ridge"]),
        threshold=float(cfg["kernel_threshold"]), alpha=float(settings.get("alpha", .05)),
        warmup_input_steps=warmup, history_steps=history,
        original_warmup_input_steps=original_warmup, original_history_steps=original_history,
        original_test_samples=original_samples, input_dim=_integer(cfg["input_dim"], "input_dim"))


def _read_original(path, recipe):
    with np.load(path, allow_pickle=False) as original:
        weights = np.asarray(original["readout_weights"], dtype=float)
        fit_count = int(original["fit_replicates"]) if "fit_replicates" in original else 1
        if weights.ndim != 2 or fit_count != 1:
            raise ValueError("legacy reach audit requires a single-fit archive; multi-fit navigation recipes need an explicitly matched audit")
        taus = np.asarray(original["taus"], dtype=float)
        if taus.tolist() != recipe["original_taus"]:
            raise ValueError("saved kernel time constants do not match saved learner config")
        for key, expected in (("warmup_input_steps", recipe["original_warmup_input_steps"]),
                              ("history_steps", recipe["original_history_steps"]),
                              ("train_samples", recipe["train_samples"]),
                              ("test_samples", recipe["original_test_samples"])):
            if int(original[key]) != expected:
                raise ValueError(f"saved kernel {key} differs from the original config")
        if not math.isclose(float(original["ridge"]), recipe["ridge"], rel_tol=1e-12):
            raise ValueError("saved ridge differs from the original config")
        return dict(weights=weights,
                    scores=np.asarray(original["scores"], dtype=float),
                    reference_variances=np.asarray(original["reference_variances"], dtype=float),
                    training_mean=(np.asarray(original["training_mean"], dtype=float)
                                   if "training_mean" in original else None))


def _start_stream(progress, recipe, seed, stream):
    history = _history(seed, stream, recipe["input_dim"],
                       recipe["original_history_steps"], recipe["history_steps"])
    _, target_state = _targets(history, recipe["taus"], np.zeros(len(recipe["taus"])))
    rng = _body_rng(seed, stream)
    progress.update(stream=stream, phase="warmup", warmup_cursor=0,
                    scored_cursor=0, hidden=None, target_state=target_state,
                    body_rng=rng.bit_generator.state, train_chunks=[],
                    sse=np.zeros(len(recipe["taus"])), zero_sse=np.zeros(len(recipe["taus"])),
                    prefix_sse=np.zeros(len(recipe["taus"])), prefix_count=0)
    progress.setdefault("history_sha256", {})[str(stream)] = hashlib.sha256(history.tobytes()).hexdigest()
    return history


def _complete_report(progress, recipe, original):
    scores = np.asarray(progress["replicate_scores"])
    report = summarize_scores(recipe["taus"], scores, recipe["threshold"],
                              primary_tau=recipe["primary_tau"], alpha=recipe["alpha"],
                              original_taus=recipe["original_taus"])
    report.update(contract=CONTRACT, status="complete", numerical_resolved=True,
                  mode=recipe["mode"], recipe=copy.deepcopy(recipe),
                  optimizer_updates=0, readout_refitted=recipe["mode"] == "refined_grid",
                  warmup_changed=recipe["warmup_input_steps"] != recipe["original_warmup_input_steps"],
                  target_history_changed=recipe["history_steps"] != recipe["original_history_steps"],
                  history_extension="separately seeded prefix prepended to the complete original history",
                  history_sha256=progress["history_sha256"],
                  zero_predictor_replicate_scores=progress["zero_scores"],
                  raw_chunks=progress["raw_chunks"])
    if recipe["mode"] == "retained_readout":
        actual = np.asarray(progress["prefix_scores"])
        expected = original["scores"]
        n = min(len(actual), len(expected))
        difference = actual[:n] - expected[:n]
        report["original_prefix_comparison"] = dict(
            samples_per_stream=recipe["original_test_samples"], matched_streams=n,
            saved_replicate_scores=expected[:n].tolist(), audit_replicate_scores=actual[:n].tolist(),
            differences=difference.tolist(), maximum_absolute_score_difference=float(np.abs(difference).max()),
            scope="same readout, input stream prefixes, target history and network warmup; floating-point backend differences may remain")
    return report


def run_reach(state, cfg, settings, seed, job):
    """Measure a frozen origin, committing each forward chunk through ``job``.

    ``job`` provides mutable ``state``, durable ``commit()``, ``directory`` and
    compressed ``save_npz(name, **arrays)``.  The caller verifies artifact hashes
    on resume and owns the output lock.  Numerical failures are durable terminal
    results; interruption, I/O failure and resource exhaustion propagate so they
    can be resumed from the last committed chunk.  Reach commits every chunk;
    checkpoint_chunks (used by other audits) does not coarsen this cursor.
    """
    recipe = _recipe(cfg, settings)
    if not np.isfinite(recipe["ridge"]) or recipe["ridge"] <= 0:
        raise ValueError("ridge must be finite and positive")
    if not 0 < recipe["alpha"] < 1:
        raise ValueError("alpha must lie in (0,1)")
    seed = _integer(seed, "seed", 0)
    if int(state.get("seed", seed)) != seed:
        raise ValueError("frozen-state seed differs from the audit stream seed")
    original_path = Path(settings["saved_kernel_path"])
    identity = hashlib.sha256(json.dumps(dict(recipe=recipe, seed=seed,
                                              saved_kernel_path=str(original_path.resolve())),
                                        sort_keys=True).encode()).hexdigest()
    progress = job.state.setdefault("reach", {})
    last_log = time.monotonic()

    def progress_log():
        nonlocal last_log
        now = time.monotonic()
        if now - last_log >= 30:
            phase = progress.get("phase")
            cursor = progress.get("warmup_cursor" if phase == "warmup" else "scored_cursor", 0)
            total = (recipe["warmup_input_steps"] if phase == "warmup" else
                     recipe["train_samples"] if progress.get("stream") == 0 else recipe["test_samples"])
            print(f"reach audit mode={recipe['mode']} stream={progress.get('stream')}/"
                  f"{recipe['test_replicates']} phase={phase} steps={cursor}/{total}", flush=True)
            last_log = now
    if progress and progress.get("identity") != identity:
        raise ValueError("reach audit resume recipe differs from its checkpoint")
    if progress.get("status") in ("complete", "numerical_failure"):
        return copy.deepcopy(progress["report"])
    original = _read_original(original_path, recipe)
    try:
        if not progress:
            progress.update(identity=identity, status="running", replicate_scores=[],
                            prefix_scores=[], zero_scores=[], raw_chunks=[])
            if recipe["mode"] == "retained_readout":
                progress["weights"] = _finite(original["weights"], "saved readout weights").copy()
                progress["variances"] = _finite(original["reference_variances"], "reference variances").copy()
                if np.any(progress["variances"] <= 0):
                    raise FloatingPointError("nonpositive reference variance")
                job.save_npz("readout.npz", weights=progress["weights"],
                             taus=np.asarray(recipe["taus"]), reference_variances=progress["variances"])
                first = 1
            else:
                progress["variances"] = np.asarray(kernel_reference_variances(recipe["taus"]))
                first = 0
            _start_stream(progress, recipe, seed, first)
            job.commit()
        model = state["model"]
        if hasattr(model, "eval"):
            model.eval()
        while progress["stream"] <= recipe["test_replicates"]:
            stream = progress["stream"]
            history = _history(seed, stream, recipe["input_dim"],
                               recipe["original_history_steps"], recipe["history_steps"])
            warmup_values = history[-recipe["warmup_input_steps"]:]
            while progress["phase"] == "warmup":
                start = progress["warmup_cursor"]
                end = min(len(warmup_values), start + recipe["chunk_steps"])
                _, progress["hidden"] = _features(state, warmup_values[start:end], progress["hidden"], keep=False)
                progress["warmup_cursor"] = end
                if end == len(warmup_values):
                    progress["phase"] = "scored"
                job.commit()
                progress_log()
            count = recipe["train_samples"] if stream == 0 else recipe["test_samples"]
            rng = _body_rng(seed, stream)
            rng.bit_generator.state = progress["body_rng"]
            while progress["scored_cursor"] < count:
                start = progress["scored_cursor"]
                end = min(count, start + recipe["chunk_steps"])
                inputs = rng.standard_normal((end - start, recipe["input_dim"])).astype(np.float32)
                targets, next_target = _targets(inputs, recipe["taus"], progress["target_state"])
                features, next_hidden = _features(state, inputs, progress["hidden"])
                name = f"stream{stream:03d}_scored{start:09d}_{end:09d}.npz"
                if stream == 0:
                    job.save_npz(name, inputs=inputs, targets=targets, features=features)
                    progress["train_chunks"].append(name)
                else:
                    predictions = _finite(features @ progress["weights"], "readout predictions")
                    squared = _finite((predictions - targets) ** 2, "squared prediction errors")
                    progress["sse"] += squared.sum(axis=0)
                    progress["zero_sse"] += (targets ** 2).sum(axis=0)
                    prefix_length = max(0, min(end, recipe["original_test_samples"]) - start)
                    if prefix_length:
                        progress["prefix_sse"] += squared[:prefix_length].sum(axis=0)
                        progress["prefix_count"] += prefix_length
                    job.save_npz(name, inputs=inputs, targets=targets, predictions=predictions)
                    progress["raw_chunks"].append(name)
                progress.update(scored_cursor=end, hidden=next_hidden, target_state=next_target,
                                body_rng=rng.bit_generator.state)
                job.commit()
                progress_log()
            if stream == 0:
                feature_parts, target_parts = [], []
                for name in progress["train_chunks"]:
                    with np.load(Path(job.directory) / name, allow_pickle=False) as part:
                        feature_parts.append(part["features"])
                        target_parts.append(part["targets"])
                features, targets = np.concatenate(feature_parts), np.concatenate(target_parts)
                penalty = np.eye(features.shape[1]) * recipe["ridge"] * len(features)
                penalty[-1, -1] = 0
                progress["weights"] = _finite(np.linalg.solve(features.T @ features + penalty,
                                                               features.T @ targets), "fitted readout weights")
                job.save_npz("readout.npz", weights=progress["weights"], taus=np.asarray(recipe["taus"]),
                             reference_variances=progress["variances"], training_mean=targets.mean(axis=0))
            else:
                variances = progress["variances"]
                scores = _finite(1 - progress["sse"] / count / variances, "replicate scores")
                zero = _finite(1 - progress["zero_sse"] / count / variances, "zero predictor scores")
                prefix = _finite(1 - progress["prefix_sse"] / progress["prefix_count"] / variances,
                                 "prefix scores")
                progress["replicate_scores"].append(scores.tolist())
                progress["zero_scores"].append(zero.tolist())
                progress["prefix_scores"].append(prefix.tolist())
            if stream == recipe["test_replicates"]:
                progress["stream"] += 1
                job.commit()
            else:
                _start_stream(progress, recipe, seed, stream + 1)
                job.commit()
        report = _complete_report(progress, recipe, original)
        progress.update(status="complete", report=report)
        job.commit()
        return copy.deepcopy(report)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        report = dict(contract=CONTRACT, status="numerical_failure", numerical_resolved=False,
                      mode=recipe["mode"], recipe=recipe, optimizer_updates=0,
                      failure=str(exc), stream=progress.get("stream"), phase=progress.get("phase"),
                      scored_cursor=progress.get("scored_cursor", 0),
                      completed_test_streams=len(progress.get("replicate_scores", [])),
                      no_retry=True, partial_streams_not_used_for_precision=True)
        progress.update(status="numerical_failure", report=report)
        job.commit()
        return copy.deepcopy(report)
