"""Fixed pooled readout: three independent blocks, one fit, held-out streams.

This instrument is shared by development remeasurement and fresh validation.
Only the network seed changes its input streams; controls remain paired.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.navigation_observations import pooled_settings as settings, endpoint, CONTRACT, RNG_NAMESPACE
from rstlib.core.rnn_reach import kernel_reference_variances
from rstlib.experiments.navigation_audit_reach import _features, _targets, summarize_scores
from rstlib.experiments.navigation_readout_comparison import ridge_weights, training_mse





def forward_budget(recipe, origins):
    steps = ((recipe["fitting_blocks"] + recipe["test_replicates"]) * recipe["warmup_steps"]
             + recipe["total_fitting_samples"] + recipe["test_replicates"] * recipe["test_samples"])
    return dict(optimizer_updates=0, per_origin_forward_steps=steps,
        total_forward_steps=origins * steps, ridge_solves_per_origin=1,
        total_fitting_samples=recipe["total_fitting_samples"])


def stream_rng(recipe, seed, role, stream, part):
    return np.random.default_rng(np.random.SeedSequence(
        [seed, recipe["rng_namespace"], {"fit": 0, "test": 1}[role], stream, part]))


def _start(p, recipe, seed, role, stream):
    import hashlib
    history = stream_rng(recipe, seed, role, stream, 0).standard_normal(
        (recipe["history_steps"], recipe["input_dim"])).astype(np.float32)
    _, carry = _targets(history, recipe["taus"], np.zeros(len(recipe["taus"])))
    p.update(role=role, stream=stream, phase="warmup", cursor=0, hidden=None,
        target_state=carry, rng_state=stream_rng(recipe, seed, role, stream, 1).bit_generator.state,
        gram=None, cross=None, squares=None, sse=None, error_sum=None)
    p["history_hashes"][f"{role}:{stream}"] = hashlib.sha256(history.tobytes()).hexdigest()


def _assemble(p, recipe, job):
    gram = cross = squares = None
    count = 0
    for name in p["fit_statistics"]:
        with np.load(job.directory / name, allow_pickle=False) as z:
            gram = z["gram"] if gram is None else gram + z["gram"]
            cross = z["cross"] if cross is None else cross + z["cross"]
            squares = z["target_squares"] if squares is None else squares + z["target_squares"]
            count += int(z["count"])
    if count != recipe["total_fitting_samples"]:
        raise ValueError("pooled sample count differs from the declared budget")
    w = ridge_weights(gram, cross, count, recipe["ridge"])
    variances = np.asarray(kernel_reference_variances(recipe["taus"]))
    p["training_scores"] = (1 - training_mse(w, gram, cross, squares, count) / variances).tolist()
    job.save_npz("readout_weights.npz", weights=w, count=np.asarray(count),
                 ridge=np.asarray(recipe["ridge"]), taus=np.asarray(recipe["taus"]))


def run_probe(state, recipe, seed, job):
    """No optimizer; each forward chunk commits its carry, RNG and statistics."""
    from rstlib.experiments.rnn_navigation import model_fingerprint, _digest
    model = state["model"]
    fingerprint = model_fingerprint(model)
    identity = _digest(dict(contract=CONTRACT, recipe=recipe, seed=seed, model=fingerprint))
    if job.state and job.state.get("identity_hash") != identity:
        raise storage.IdentityMismatch("pooled recipe, seed or frozen model changed")
    if "result" in job.state:
        return copy.deepcopy(job.state["result"])
    if not job.state:
        job.state.update(identity_hash=identity, progress=dict(fit_statistics=[], history_hashes={},
            evaluations=[], raw_chunks=[]))
        _start(job.state["progress"], recipe, seed, "fit", 0)
        job.commit()
    p = job.state["progress"]
    previous = model.training
    model.eval()
    weights = None
    last_log = time.monotonic()
    variance = np.asarray(kernel_reference_variances(recipe["taus"]))
    try:
        while p["role"] != "done":
            role, stream = p["role"], p["stream"]
            if p["phase"] == "warmup":
                history = stream_rng(recipe, seed, role, stream, 0).standard_normal(
                    (recipe["history_steps"], recipe["input_dim"])).astype(np.float32)
                warmup = history[-recipe["warmup_steps"]:]
                while p["cursor"] < len(warmup):
                    stop = min(len(warmup), p["cursor"] + recipe["chunk_steps"])
                    _, p["hidden"] = _features(state, warmup[p["cursor"]:stop], p["hidden"], keep=False)
                    if not np.isfinite(p["hidden"]).all():
                        raise FloatingPointError("nonfinite pooled warmup carry")
                    p["cursor"] = stop
                    job.commit()
                    if time.monotonic() - last_log >= 30:
                        print(f"reach {role} stream={stream} warmup={stop}/{len(warmup)}", flush=True)
                        last_log = time.monotonic()
                p.update(phase="score", cursor=0)
                job.commit()
            rng = stream_rng(recipe, seed, role, stream, 1)
            rng.bit_generator.state = p["rng_state"]
            count = recipe["samples_per_block"] if role == "fit" else recipe["test_samples"]
            if role == "test" and weights is None:
                with np.load(job.directory / "readout_weights.npz", allow_pickle=False) as z:
                    weights = z["weights"]
            while p["cursor"] < count:
                start = p["cursor"]
                stop = min(count, start + recipe["chunk_steps"])
                inputs = rng.standard_normal((stop-start, recipe["input_dim"])).astype(np.float32)
                target, carry = _targets(inputs, recipe["taus"], p["target_state"])
                x, hidden = _features(state, inputs, p["hidden"])
                if not np.isfinite(x).all() or not np.isfinite(target).all():
                    raise FloatingPointError("nonfinite pooled features or targets")
                name = f"{role}{stream:03d}_{start:09d}_{stop:09d}.npz"
                arrays = dict(inputs=inputs, targets=target)
                if role == "fit":
                    for key, value in (("gram", x.T @ x), ("cross", x.T @ target),
                                       ("squares", (target*target).sum(0))):
                        p[key] = value if p[key] is None else p[key] + value
                else:
                    pred = x @ weights
                    error = pred-target
                    sse, es = (error*error).sum(0), error.sum(0)
                    if not np.isfinite(sse).all():
                        raise FloatingPointError("nonfinite pooled errors")
                    p["sse"] = sse if p["sse"] is None else p["sse"] + sse
                    p["error_sum"] = es if p["error_sum"] is None else p["error_sum"] + es
                    arrays.update(predictions=pred, squared_error_sum=sse, error_sum=es)
                job.save_npz(name, **arrays)
                p["raw_chunks"].append(name)
                p.update(cursor=stop, hidden=hidden, target_state=carry, rng_state=rng.bit_generator.state)
                job.commit()
                if time.monotonic() - last_log >= 30:
                    print(f"reach {role} stream={stream} steps={stop}/{count}", flush=True)
                    last_log = time.monotonic()
            if role == "fit":
                name = f"fit{stream:03d}_statistics.npz"
                job.save_npz(name, gram=p["gram"], cross=p["cross"], target_squares=p["squares"], count=np.asarray(count))
                p["fit_statistics"].append(name)
                if stream+1 < recipe["fitting_blocks"]:
                    _start(p, recipe, seed, role, stream+1)
                else:
                    _assemble(p, recipe, job)
                    _start(p, recipe, seed, "test", 0)
            else:
                p["evaluations"].append(dict(stream=stream, scores=(1-p["sse"]/count/variance).tolist(),
                    mean_error=(p["error_sum"]/count).tolist()))
                if stream+1 < recipe["test_replicates"]:
                    _start(p, recipe, seed, role, stream+1)
                else:
                    p["role"] = "done"
            job.commit()
        result = dict(contract=CONTRACT, status="complete", optimizer_updates=0, recipe=recipe,
            seed=seed, model_sha256_before=fingerprint, model_sha256_after=model_fingerprint(model),
            evaluations=p["evaluations"], training_scores=p["training_scores"],
            history_hashes=p["history_hashes"], fit_statistics=p["fit_statistics"],
            raw_chunks=p["raw_chunks"], weights_artifact="readout_weights.npz")
        if result["model_sha256_after"] != fingerprint:
            raise RuntimeError("pooled probe changed the frozen network")
        job.state["result"] = result
        job.commit()
        return copy.deepcopy(result)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        if model_fingerprint(model) != fingerprint:
            raise RuntimeError("pooled probe changed the frozen network") from exc
        job.save_npz("numerical_failure.npz", failure=np.asarray(str(exc)), cursor=np.asarray(p["cursor"]))
        job.state["result"] = dict(contract=CONTRACT, status="numerical_failure", optimizer_updates=0,
            recipe=recipe, seed=seed, failure=str(exc), role=p["role"], stream=p["stream"], cursor=p["cursor"],
            model_sha256_before=fingerprint, model_sha256_after=fingerprint, no_retry=True)
        job.commit()
        return copy.deepcopy(job.state["result"])
    finally:
        model.train(previous)


