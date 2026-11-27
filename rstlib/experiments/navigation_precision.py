"""Extend held-out precision without refitting a completed pooled readout.

The original streams remain part of the endpoint. New streams continue their
declared namespace; no outcome-dependent stopping or replacement is allowed.
"""
from __future__ import annotations

import copy
import hashlib
import time

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.rnn_reach import kernel_reference_variances
from rstlib.experiments.navigation_pooled_reach import _features, _targets, _start, stream_rng

CONTRACT = "pooled_readout_precision_extension_32_streams"


def settings(profile, original_recipe):
    if profile not in {"smoke", "full"}:
        raise ValueError("precision profile must be smoke or full")
    previous, total = (3, 6) if profile == "smoke" else (8, 32)
    if original_recipe.get("test_replicates") != previous:
        raise ValueError("precision requires the original, unextended pooled endpoint")
    recipe = copy.deepcopy(original_recipe)
    recipe["test_replicates"] = total
    return recipe


def forward_budget(recipe, original_recipe, origins):
    additional = recipe["test_replicates"] - original_recipe["test_replicates"]
    per_origin = additional * (recipe["warmup_steps"] + recipe["test_samples"])
    return dict(optimizer_updates=0, readout_refits=0, additional_streams=additional,
                retained_streams=original_recipe["test_replicates"],
                total_streams=recipe["test_replicates"],
                per_origin_forward_steps=per_origin,
                total_forward_steps=origins * per_origin)


def validate_extension(original, recipe, seed):
    old = original["recipe"]
    if (original.get("status") != "complete" or original.get("seed") != seed
            or recipe.get("test_replicates", 0) <= old.get("test_replicates", 0)
            or {k: v for k, v in recipe.items() if k != "test_replicates"}
               != {k: v for k, v in old.items() if k != "test_replicates"}
            or [v.get("stream") for v in original.get("evaluations", [])]
               != list(range(old["test_replicates"]))):
        raise storage.CheckpointIntegrityError("precision must retain the complete original recipe and streams")
    scores = np.asarray([v["scores"] for v in original["evaluations"]], float)
    if scores.shape != (old["test_replicates"], len(old["taus"])) or not np.isfinite(scores).all():
        raise storage.CheckpointIntegrityError("original pooled scores are invalid")


def run_extension(state, original, recipe, weights, weights_sha256, seed, job):
    """Evaluate only new streams, committing every forward chunk and RNG carry."""
    from rstlib.experiments.rnn_navigation import model_fingerprint, _digest
    validate_extension(original, recipe, seed)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 2 or weights.shape[1] != len(recipe["taus"]) or not np.isfinite(weights).all():
        raise storage.CheckpointIntegrityError("saved pooled weights are invalid")
    model = state["model"]
    fingerprint = model_fingerprint(model)
    if any(original.get(k) != fingerprint for k in ("model_sha256_before", "model_sha256_after")):
        raise storage.CheckpointIntegrityError("precision model differs from the original pooled readout")
    identity = _digest(dict(contract=CONTRACT, recipe=recipe, seed=seed, model=fingerprint,
        original_result_sha256=_digest(original), weights_sha256=weights_sha256,
        weights_array_sha256=hashlib.sha256(np.ascontiguousarray(weights).tobytes()).hexdigest()))
    if job.state and job.state.get("identity_hash") != identity:
        raise storage.IdentityMismatch("precision recipe, original measurement, weights or model changed")
    if "result" in job.state:
        return copy.deepcopy(job.state["result"])
    first = original["recipe"]["test_replicates"]
    if not job.state:
        job.state.update(identity_hash=identity, progress=dict(
            history_hashes=copy.deepcopy(original["history_hashes"]),
            evaluations=copy.deepcopy(original["evaluations"]), raw_chunks=[]))
        _start(job.state["progress"], recipe, seed, "test", first)
        job.commit()
    p = job.state["progress"]
    previous = model.training
    model.eval()
    variance = np.asarray(kernel_reference_variances(recipe["taus"]))
    last_log = time.monotonic()
    base_result = dict(contract=CONTRACT, seed=seed, recipe=copy.deepcopy(recipe),
        source_recipe=copy.deepcopy(original["recipe"]), optimizer_updates=0, readout_refits=0,
        inherited_stream_count=first, additional_stream_ids=list(range(first, recipe["test_replicates"])),
        original_result_sha256=_digest(original), weights_sha256=weights_sha256,
        model_sha256_before=fingerprint, training_scores=copy.deepcopy(original["training_scores"]))
    try:
        while p["role"] != "done":
            stream = p["stream"]
            if p["phase"] == "warmup":
                history = stream_rng(recipe, seed, "test", stream, 0).standard_normal(
                    (recipe["history_steps"], recipe["input_dim"])).astype(np.float32)
                warmup = history[-recipe["warmup_steps"]:]
                while p["cursor"] < len(warmup):
                    stop = min(len(warmup), p["cursor"] + recipe["chunk_steps"])
                    _, p["hidden"] = _features(state, warmup[p["cursor"]:stop], p["hidden"], keep=False)
                    if not np.isfinite(p["hidden"]).all():
                        raise FloatingPointError("nonfinite precision warmup carry")
                    p["cursor"] = stop
                    job.commit()
                    if time.monotonic() - last_log >= 30:
                        print(f"precision stream={stream} warmup={stop}/{len(warmup)}", flush=True)
                        last_log = time.monotonic()
                p.update(phase="score", cursor=0)
                job.commit()
            rng = stream_rng(recipe, seed, "test", stream, 1)
            rng.bit_generator.state = p["rng_state"]
            while p["cursor"] < recipe["test_samples"]:
                start = p["cursor"]
                stop = min(recipe["test_samples"], start + recipe["chunk_steps"])
                inputs = rng.standard_normal((stop-start, recipe["input_dim"])).astype(np.float32)
                target, carry = _targets(inputs, recipe["taus"], p["target_state"])
                x, hidden = _features(state, inputs, p["hidden"])
                if not np.isfinite(x).all() or not np.isfinite(target).all():
                    raise FloatingPointError("nonfinite precision features or targets")
                prediction = x @ weights
                error = prediction-target
                sse, es = (error*error).sum(0), error.sum(0)
                if not np.isfinite(sse).all() or not np.isfinite(es).all():
                    raise FloatingPointError("nonfinite precision readout errors")
                p["sse"] = sse if p["sse"] is None else p["sse"] + sse
                p["error_sum"] = es if p["error_sum"] is None else p["error_sum"] + es
                name = f"test{stream:03d}_{start:09d}_{stop:09d}.npz"
                job.save_npz(name, inputs=inputs, targets=target, predictions=prediction,
                             squared_error_sum=sse, error_sum=es)
                p["raw_chunks"].append(name)
                p.update(cursor=stop, hidden=hidden, target_state=carry, rng_state=rng.bit_generator.state)
                job.commit()
                if time.monotonic() - last_log >= 30:
                    print(f"precision stream={stream} steps={stop}/{recipe['test_samples']}", flush=True)
                    last_log = time.monotonic()
            p["evaluations"].append(dict(stream=stream,
                scores=(1-p["sse"]/recipe["test_samples"]/variance).tolist(),
                mean_error=(p["error_sum"]/recipe["test_samples"]).tolist()))
            if stream+1 < recipe["test_replicates"]:
                _start(p, recipe, seed, "test", stream+1)
            else:
                p["role"] = "done"
            job.commit()
        if p["evaluations"][:first] != original["evaluations"]:
            raise storage.CheckpointIntegrityError("precision changed inherited evaluation streams")
        result = dict(base_result, status="complete", evaluations=p["evaluations"],
            history_hashes=p["history_hashes"], raw_chunks=p["raw_chunks"],
            model_sha256_after=model_fingerprint(model))
        if result["model_sha256_after"] != fingerprint:
            raise RuntimeError("precision measurement changed the frozen network")
        job.state["result"] = result
        job.commit()
        return copy.deepcopy(result)
    except FloatingPointError as exc:
        if model_fingerprint(model) != fingerprint:
            raise RuntimeError("precision measurement changed the frozen network") from exc
        job.save_npz("numerical_failure.npz", failure=np.asarray(str(exc)), cursor=np.asarray(p["cursor"]))
        job.state["result"] = dict(base_result, status="numerical_failure", failure=str(exc),
            stream=p["stream"], cursor=p["cursor"], evaluations=p["evaluations"],
            raw_chunks=p["raw_chunks"], model_sha256_after=fingerprint, no_retry=True)
        job.commit()
        return copy.deepcopy(job.state["result"])
    finally:
        model.train(previous)
