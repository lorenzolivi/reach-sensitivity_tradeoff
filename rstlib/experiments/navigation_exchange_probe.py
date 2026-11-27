"""Nested pooled readouts on frozen networks, with compact resumable evidence.

Three independent histories contribute n rows each to each pooled fit. Every
fit sees the same held-out features, generated once. Only sufficient statistics
are archived: no large hidden-feature or per-row prediction arrays.
"""
from __future__ import annotations

import copy
import hashlib
import time

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.core.rnn_reach import kernel_reference_variances
from rstlib.experiments.navigation_audit_reach import _features as plain_features, _targets
from rstlib.experiments.navigation_pooled_reach import stream_rng
from rstlib.experiments.navigation_readout_comparison import ridge_weights, training_mse
from rstlib.experiments.navigation_scaling_probe import _features as measured_features
from rstlib.experiments.navigation_matched_spectrum import fit_spectrum, spectrum_settings

CONTRACT = "frozen_pooled_nested_budget_exchange_calibration"
RNG_NAMESPACE = 79800000


def validate_recipe(recipe):
    r = copy.deepcopy(recipe)
    if r.get("fitting_blocks") != 3 or r.get("ridge") != .0001 or r.get("intercept_penalized") is not False:
        raise ValueError("exchange keeps three pooled histories, ridge 1e-4 and an unpenalized intercept")
    budgets = r.get("samples_per_block")
    if (not isinstance(budgets, list) or not budgets or
            any(type(v) is not int or v < 4 for v in budgets) or budgets != sorted(set(budgets))):
        raise ValueError("samples_per_block must be a nonempty increasing list of distinct budgets")
    for key in ("input_dim", "test_replicates", "test_samples", "warmup_steps", "history_steps", "chunk_steps", "rng_namespace"):
        if type(r.get(key)) is not int or r[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    taus = np.asarray(r.get("taus"), float)
    if (taus.ndim != 1 or len(taus) < 2 or not np.isfinite(taus).all() or
            np.any(taus <= 1) or np.any(np.diff(taus) <= 0) or r.get("primary_tau") not in taus):
        raise ValueError("ordered time constants above one and a measured primary_tau are required")
    if r["history_steps"] < r["warmup_steps"] or r["test_replicates"] < 2:
        raise ValueError("history must cover warmup and at least two independent tests are required")
    if not 0 < r.get("alpha", 0) < 1 or r.get("threshold") != .5:
        raise ValueError("invalid alpha or altered score threshold")
    r["total_fitting_samples"] = [3*n for n in budgets]
    return r


def _start(p, recipe, seed, role, stream):
    history = stream_rng(recipe, seed, role, stream, 0).standard_normal(
        (recipe["history_steps"], recipe["input_dim"])).astype(np.float32)
    _, carry = _targets(history, recipe["taus"], np.zeros(len(recipe["taus"])))
    p.update(role=role, stream=stream, phase="warmup", cursor=0, segment_start=0,
        hidden=None, target_state=carry,
        rng_state=stream_rng(recipe, seed, role, stream, 1).bit_generator.state,
        gram=None, cross=None, squares=None, sse=None, error_sum=None, rate_sum=None)
    p["history_hashes"][f"{role}:{stream}"] = hashlib.sha256(history.tobytes()).hexdigest()


def _save_segment(p, job):
    start, stop = p["segment_start"], p["cursor"]
    name = f"fit{p['stream']:03d}_{start:09d}_{stop:09d}_statistics.npz"
    dimension = len(p["gram"])
    # Store the symmetric Gram once; reconstruction retains float64 precision.
    job.save_npz(name, gram_upper=p["gram"][np.triu_indices(dimension)], feature_count=np.asarray(dimension),
        cross=p["cross"], target_squares=p["squares"],
        count=np.asarray(stop-start), start=np.asarray(start), stop=np.asarray(stop), stream=np.asarray(p["stream"]))
    p["fit_statistics"].append(dict(artifact=name, stream=p["stream"], start=start, stop=stop))
    p.update(gram=None, cross=None, squares=None, segment_start=stop)


def _assemble(p, recipe, job):
    weights, training = [], []
    variance = np.asarray(kernel_reference_variances(recipe["taus"]))
    gram = cross = squares = None
    count = 0
    for n in recipe["samples_per_block"]:
        # Each disjoint fitting segment enters exactly once. All budgets share
        # prefixes of the same three streams, not independently redrawn rows.
        chunks = [row for row in p["fit_statistics"] if row["stop"] == n]
        if len(chunks) != 3 or {z["stream"] for z in chunks} != {0, 1, 2}:
            raise storage.CheckpointIntegrityError("nested budget lacks its three fitting segments")
        for row in chunks:
            with np.load(job.directory/row["artifact"], allow_pickle=False) as z:
                dimension = int(z["feature_count"])
                upper = np.triu_indices(dimension)
                reconstructed = np.zeros((dimension, dimension), dtype=np.float64)
                reconstructed[upper] = z["gram_upper"]
                reconstructed[(upper[1], upper[0])] = z["gram_upper"]
                gram = reconstructed if gram is None else gram+reconstructed
                cross = z["cross"] if cross is None else cross+z["cross"]
                squares = z["target_squares"] if squares is None else squares+z["target_squares"]
                count += int(z["count"])
        if count != 3*n:
            raise storage.CheckpointIntegrityError("pooled nested budget has the wrong sample count")
        w = ridge_weights(gram, cross, count, recipe["ridge"])
        weights.append(w)
        training.append((1-training_mse(w, gram, cross, squares, count)/variance).tolist())
    job.save_npz("pooled_readouts.npz", weights=np.stack(weights),
        samples_per_block=np.asarray(recipe["samples_per_block"]),
        total_fitting_samples=np.asarray(recipe["total_fitting_samples"]),
        ridge=np.asarray(recipe["ridge"]), training_scores=np.asarray(training))
    p["training_scores"] = training


def _matched(p, recipe, cfg, job):
    rates = np.asarray([row["rate_sum"] for row in p["evaluations"]], float)
    tau = recipe["test_samples"]/rates
    if not np.isfinite(tau).all() or (tau <= 0).any():
        raise FloatingPointError("invalid matched stationary time scales")
    scfg = spectrum_settings(cfg)
    per_stream = [dict(stream=i, fit=fit_spectrum(row, scfg), tau_max=float(row.max()),
        tau_q99=float(np.quantile(row, .99)), empirical_all_neuron_log_tau_variance=float(np.var(np.log(row))))
        for i, row in enumerate(tau)]
    job.save_npz("matched_spectrum.npz", rate_sums=rates, tau_by_stream=tau,
        scored_steps=np.asarray(recipe["test_samples"]), warmup_steps=np.asarray(recipe["warmup_steps"]))
    return dict(pooled_fit=fit_spectrum(tau, scfg), trajectories=per_stream,
        tau_max=float(tau.max()), tau_q99=float(np.quantile(tau, .99)),
        empirical_all_neuron_log_tau_variance=float(np.var(np.log(tau))),
        support=scfg, window_steps=recipe["test_samples"], warmup_steps=recipe["warmup_steps"],
        trajectory_count=len(tau), rates_artifact="matched_spectrum.npz",
        rate_convention="float64 mean negative log1p(-gate) over exactly the held-out scored inputs",
        pooling="trajectory-by-neuron time scales after averaging each neuron's rates within each stream",
        uncertainty_scope="streams share a frozen trained network; neurons are not independent training replicates",
        interpretation="matched long-drive spectrum; stationarity and fitted-family adequacy remain diagnostics, not assumed from warmup length")


def run_probe(state, recipe, seed, cfg, job):
    """Commit hidden state, RNG, score sums and fit statistics after each chunk."""
    from rstlib.experiments.rnn_navigation import model_fingerprint, _digest
    recipe = validate_recipe(recipe)
    model = state["model"]
    fingerprint = model_fingerprint(model)
    identity = _digest(dict(contract=CONTRACT, recipe=recipe, seed=seed, model=fingerprint,
        spectral_settings=spectrum_settings(cfg)))
    if job.state and job.state.get("identity_hash") != identity:
        raise storage.IdentityMismatch("exchange recipe, spectrum settings, seed or model changed")
    if "result" in job.state:
        return copy.deepcopy(job.state["result"])
    if not job.state:
        job.state.update(identity_hash=identity, progress=dict(fit_statistics=[], evaluations=[],
            evaluation_chunks=[], history_hashes={}))
        _start(job.state["progress"], recipe, seed, "fit", 0)
        job.commit()
    p, weights = job.state["progress"], None
    previous = model.training
    model.eval()
    variance = np.asarray(kernel_reference_variances(recipe["taus"]))
    last_log = time.monotonic()
    try:
        while p["role"] != "done":
            role, stream = p["role"], p["stream"]
            if p["phase"] == "warmup":
                history = stream_rng(recipe, seed, role, stream, 0).standard_normal(
                    (recipe["history_steps"], recipe["input_dim"])).astype(np.float32)
                warmup = history[-recipe["warmup_steps"]:]
                while p["cursor"] < len(warmup):
                    stop = min(len(warmup), p["cursor"]+recipe["chunk_steps"])
                    _, p["hidden"] = plain_features(state, warmup[p["cursor"]:stop], p["hidden"], keep=False)
                    if not np.isfinite(p["hidden"]).all():
                        raise FloatingPointError("nonfinite exchange warmup carry")
                    p["cursor"] = stop
                    job.commit()
                    if time.monotonic()-last_log >= 30:
                        print(f"exchange {role} stream={stream} warmup={stop}/{len(warmup)}", flush=True)
                        last_log = time.monotonic()
                p.update(phase="score", cursor=0)
                job.commit()
            rng = stream_rng(recipe, seed, role, stream, 1)
            rng.bit_generator.state = p["rng_state"]
            count = max(recipe["samples_per_block"]) if role == "fit" else recipe["test_samples"]
            if role == "test" and weights is None:
                with np.load(job.directory/"pooled_readouts.npz", allow_pickle=False) as z:
                    weights = z["weights"]
            while p["cursor"] < count:
                start = p["cursor"]
                boundary = next(n for n in recipe["samples_per_block"] if n > start) if role == "fit" else count
                stop = min(count, start+recipe["chunk_steps"], boundary)
                inputs = rng.standard_normal((stop-start, recipe["input_dim"])).astype(np.float32)
                target, carry = _targets(inputs, recipe["taus"], p["target_state"])
                if role == "fit":
                    x, hidden = plain_features(state, inputs, p["hidden"])
                    rates = None
                else:
                    x, hidden, rates = measured_features(state, inputs, p["hidden"], collect_rates=True)
                if not np.isfinite(x).all() or not np.isfinite(target).all():
                    raise FloatingPointError("nonfinite exchange features or targets")
                if role == "fit":
                    for key, value in (("gram", x.T@x), ("cross", x.T@target), ("squares", (target*target).sum(0))):
                        p[key] = value if p[key] is None else p[key]+value
                else:
                    # One matrix product and one backbone pass evaluate every N.
                    predictions = (x@weights.transpose(1, 0, 2).reshape(len(x[0]), -1)).reshape(len(x), len(weights), -1)
                    error = predictions-target[:, None, :]
                    sse, es = (error*error).sum(0), error.sum(0)
                    if not np.isfinite(sse).all():
                        raise FloatingPointError("nonfinite exchange prediction errors")
                    p["sse"] = sse if p["sse"] is None else p["sse"]+sse
                    p["error_sum"] = es if p["error_sum"] is None else p["error_sum"]+es
                    p["rate_sum"] = rates if p["rate_sum"] is None else p["rate_sum"]+rates
                    name = f"test{stream:03d}_{start:09d}_{stop:09d}_statistics.npz"
                    job.save_npz(name, squared_error_sum=sse, error_sum=es, rate_sum=rates,
                        target_sum=target.sum(0), target_squares=(target*target).sum(0),
                        count=np.asarray(stop-start), input_sha256=np.asarray(hashlib.sha256(inputs.tobytes()).hexdigest()))
                    p["evaluation_chunks"].append(name)
                p.update(cursor=stop, hidden=hidden, target_state=carry, rng_state=rng.bit_generator.state)
                if role == "fit" and stop == boundary:
                    _save_segment(p, job)
                job.commit()
                if time.monotonic()-last_log >= 30:
                    print(f"exchange {role} stream={stream} steps={stop}/{count}", flush=True)
                    last_log = time.monotonic()
            if role == "fit":
                if stream+1 < 3:
                    _start(p, recipe, seed, role, stream+1)
                else:
                    _assemble(p, recipe, job)
                    _start(p, recipe, seed, "test", 0)
            else:
                p["evaluations"].append(dict(stream=stream, scores=(1-p["sse"]/count/variance).tolist(),
                    mean_error=(p["error_sum"]/count).tolist(), rate_sum=p["rate_sum"].tolist()))
                if stream+1 < recipe["test_replicates"]:
                    _start(p, recipe, seed, role, stream+1)
                else:
                    p["role"] = "done"
            job.commit()
        matched = _matched(p, recipe, cfg, job)
        result = dict(contract=CONTRACT, status="complete", optimizer_updates=0, recipe=recipe, seed=seed,
            model_sha256_before=fingerprint, model_sha256_after=model_fingerprint(model),
            evaluations=p["evaluations"], training_scores=p["training_scores"], matched_spectrum=matched,
            fit_statistics=p["fit_statistics"], evaluation_chunks=p["evaluation_chunks"],
            weights_artifact="pooled_readouts.npz", history_hashes=p["history_hashes"],
            sample_budget_definition="N=3n scored rows pooled across three independently warmed fitting histories; rows need not be independent fluctuations",
            uncertainty_scope="test streams are measurement replicates; trained networks are the across-seed inference unit",
            inference="development calibration only; no automatic selection, equivalence decision or confirmation of exchange law")
        if result["model_sha256_after"] != fingerprint:
            raise RuntimeError("exchange altered frozen model weights")
        job.state["result"] = result
        job.commit()
        return copy.deepcopy(result)
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        if model_fingerprint(model) != fingerprint:
            raise RuntimeError("exchange altered frozen model weights") from exc
        job.save_npz("numerical_failure.npz", failure=np.asarray(str(exc)), cursor=np.asarray(p["cursor"]))
        job.state["result"] = dict(contract=CONTRACT, status="numerical_failure", recipe=recipe,
            optimizer_updates=0, seed=seed, failure=str(exc), role=p["role"], stream=p["stream"],
            cursor=p["cursor"], no_retry=True, model_sha256_before=fingerprint, model_sha256_after=fingerprint)
        job.commit()
        return copy.deepcopy(job.state["result"])
    finally:
        model.train(previous)
