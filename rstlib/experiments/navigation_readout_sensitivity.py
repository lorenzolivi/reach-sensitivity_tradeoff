"""Incremental fitting-stream sensitivity on an unchanged frozen checkpoint.

The diagnostic uses one fixed ridge penalty and nested sample budgets. All
refits see the same held-out streams in a single recurrent pass per stream.
It neither selects a readout setting nor supplies fresh-network inference.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from rstlib.core.rnn_reach import kernel_reference_variances
from rstlib.experiments.navigation_audit_reach import _features, _targets, summarize_scores
from rstlib.experiments.rnn_navigation import model_fingerprint


CONTRACT = "frozen_checkpoint_fitting_stream_and_sample_budget_sensitivity"
RNG_NAMESPACE = 79400000


def _integer(value, label, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer)) or not np.isfinite(value) or int(value) != value or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return int(value)


def measurement_settings(cfg, settings):
    """Validate the complete recipe; network seeds never enter the RNG recipe."""
    required = {"fitting_seeds", "evaluation_seed", "train_samples", "ridge", "taus",
                "test_replicates", "test_samples", "history_steps", "warmup_input_steps",
                "chunk_steps", "primary_tau", "threshold", "alpha"}
    if set(settings) != required:
        raise ValueError(f"readout settings differ: missing={sorted(required-set(settings))}; unknown={sorted(set(settings)-required)}")
    recipe = copy.deepcopy(settings)
    for name in ("fitting_seeds", "train_samples"):
        if not isinstance(recipe[name], (list, tuple)) or not recipe[name]:
            raise ValueError(f"{name} must be a nonempty list")
        recipe[name] = [_integer(x, name, 0 if name == "fitting_seeds" else 4) for x in recipe[name]]
        if len(set(recipe[name])) != len(recipe[name]):
            raise ValueError(f"{name} contains duplicates")
    if len(recipe["fitting_seeds"]) < 2 or len(recipe["train_samples"]) < 2:
        raise ValueError("sensitivity requires at least two fitting streams and sample budgets")
    if recipe["train_samples"] != sorted(recipe["train_samples"]):
        raise ValueError("sample budgets must be strictly increasing")
    for name in ("evaluation_seed", "test_replicates", "test_samples", "history_steps",
                 "warmup_input_steps", "chunk_steps"):
        recipe[name] = _integer(recipe[name], name, 0 if name == "evaluation_seed" else 1)
    if recipe["evaluation_seed"] in recipe["fitting_seeds"]:
        raise ValueError("evaluation seed must be distinct from fitting seeds")
    if recipe["test_replicates"] < 2 or recipe["history_steps"] < recipe["warmup_input_steps"]:
        raise ValueError("need >=2 held-out streams and target history covering warmup")
    taus = np.asarray(recipe["taus"], dtype=float)
    if taus.ndim != 1 or len(taus) < 2 or not np.isfinite(taus).all() or np.any(taus <= 0) or np.any(np.diff(taus) <= 0):
        raise ValueError("taus must be finite, positive and strictly increasing")
    recipe["taus"] = taus.tolist()
    for name in ("ridge", "primary_tau", "threshold", "alpha"):
        if isinstance(recipe[name], bool) or not isinstance(recipe[name], (int, float)) or not math.isfinite(recipe[name]):
            raise ValueError(f"{name} must be finite")
        recipe[name] = float(recipe[name])
    if recipe["ridge"] <= 0 or not 0 < recipe["alpha"] < 1 or recipe["primary_tau"] not in taus:
        raise ValueError("invalid ridge, alpha or primary time constant")
    if "kernel_ridge" in cfg and recipe["ridge"] != float(cfg["kernel_ridge"]):
        raise ValueError("sensitivity keeps the original fixed ridge penalty")
    if "kernel_threshold" in cfg and recipe["threshold"] != float(cfg["kernel_threshold"]):
        raise ValueError("sensitivity keeps the original score threshold")
    if "kernel_taus" in cfg and recipe["taus"] != list(cfg["kernel_taus"]):
        raise ValueError("sensitivity keeps the original target grid")
    recipe["input_dim"] = _integer(cfg["input_dim"], "input_dim")
    return recipe


def input_rng(seed, role, stream, part):
    """Independent fit/evaluation roles; prefixes do not depend on sample budget."""
    if role not in ("fit", "evaluation"):
        raise ValueError("invalid stream role")
    return np.random.default_rng(np.random.SeedSequence(
        [int(seed), RNG_NAMESPACE, 0 if role == "fit" else 1, int(stream), int(part)]))


def _finite(values, label):
    if not np.isfinite(values).all():
        raise FloatingPointError(f"nonfinite {label}")
    return values


def _stream_identity(recipe, progress):
    if progress["mode"] == "fit":
        return recipe["fitting_seeds"][progress["stream_index"]], "fit", 0
    return recipe["evaluation_seed"], "evaluation", progress["stream_index"]


def _start_stream(progress, recipe, mode, index):
    progress.update(mode=mode, stream_index=index, phase="warmup", cursor=0,
                    hidden=None, train_chunks=[], sse=None, feature_sum=None,
                    feature_square_sum=None, zero_sse=np.zeros(len(recipe["taus"])))
    seed, role, stream = _stream_identity(recipe, progress)
    history = input_rng(seed, role, stream, 0).standard_normal(
        (recipe["history_steps"], recipe["input_dim"])).astype(np.float32)
    _, carry = _targets(history, recipe["taus"], np.zeros(len(recipe["taus"])))
    progress["target_state"] = carry
    progress["body_rng"] = input_rng(seed, role, stream, 1).bit_generator.state
    progress["history_hashes"][f"{mode}:{index}"] = hashlib.sha256(history.tobytes()).hexdigest()


def _fit_readouts(progress, recipe, job):
    feature_parts, target_parts = [], []
    for name in progress["train_chunks"]:
        with np.load(Path(job.directory) / name, allow_pickle=False) as chunk:
            feature_parts.append(chunk["features"])
            target_parts.append(chunk["targets"])
    full_x, full_y = np.concatenate(feature_parts), np.concatenate(target_parts)
    fit_seed = recipe["fitting_seeds"][progress["stream_index"]]
    variances = np.asarray(kernel_reference_variances(recipe["taus"]))
    for n in recipe["train_samples"]:
        # Raw feature chunks retain the backbone precision; algebra uses float64,
        # matching the existing Exp1/Exp2 ridge objective, including its intercept.
        x, y = full_x[:n].astype(float), full_y[:n]
        penalty = np.eye(x.shape[1]) * recipe["ridge"] * n
        penalty[-1, -1] = 0
        weights = _finite(np.linalg.solve(x.T @ x + penalty, x.T @ y), "readout weights")
        errors = _finite((x @ weights - y) ** 2, "training squared errors")
        name = f"fit{progress['stream_index']:03d}_n{n:09d}_readout.npz"
        means, variance = x[:, :-1].mean(axis=0), x[:, :-1].var(axis=0)
        job.save_npz(name, weights=weights, feature_means=means, feature_variances=variance,
                     target_means=y.mean(axis=0), target_variances=y.var(axis=0),
                     train_scores=1-errors.mean(axis=0)/variances,
                     sample_budget=np.asarray(n), fitting_seed=np.asarray(fit_seed))
        progress["weights"].append(weights)
        progress["fits"].append(dict(fitting_seed=fit_seed, train_samples=n,
            training_scores=(1-errors.mean(axis=0)/variances).tolist(),
            training_mse=errors.mean(axis=0).tolist(),
            intercept=weights[-1].tolist(), coefficient_norm=np.linalg.norm(weights[:-1], axis=0).tolist(),
            feature_mean_rms=float(np.sqrt(np.mean(means**2))),
            mean_feature_variance=float(variance.mean()), statistics_artifact=name))


def _difference_summary(values, alpha):
    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=0)
    se = values.std(axis=0, ddof=1)/math.sqrt(len(values))
    radius = float(student_t.ppf(1-alpha/2, len(values)-1))*se
    return dict(mean=mean.tolist(), standard_error=se.tolist(),
                pointwise_interval=np.stack([mean-radius, mean+radius], axis=-1).tolist(),
                paired_test_stream_differences=values.tolist(), n_test_streams=len(values),
                scope="paired held-out streams conditional on the checkpoint and fitted readouts; pointwise intervals, no multiplicity correction or fresh-network inference")


def _report(progress, recipe, fingerprint, reference):
    # Evaluation stream, fitted readout, target: never flatten the fit and test
    # dimensions into artificial independent replicates.
    values = np.asarray(progress["replicate_scores"])
    fits = []
    for index, row in enumerate(progress["fits"]):
        precision = summarize_scores(recipe["taus"], values[:, index, :], recipe["threshold"],
                                     primary_tau=recipe["primary_tau"], alpha=recipe["alpha"])
        fits.append(dict(**row, precision=precision))
    paired = []
    for seed in recipe["fitting_seeds"]:
        indices = [i for i, fit in enumerate(fits) if fit["fitting_seed"] == seed]
        baseline = indices[0]
        for larger in indices[1:]:
            paired.append(dict(fitting_seed=seed, smaller_samples=fits[baseline]["train_samples"],
                larger_samples=fits[larger]["train_samples"],
                **_difference_summary(values[:, larger]-values[:, baseline], recipe["alpha"])))
    spread, fitting_contrasts = [], []
    for n in recipe["train_samples"]:
        indices = [i for i, fit in enumerate(fits) if fit["train_samples"] == n]
        for position, first in enumerate(indices):
            for second in indices[position+1:]:
                fitting_contrasts.append(dict(train_samples=n,
                    first_fitting_seed=fits[first]["fitting_seed"],
                    second_fitting_seed=fits[second]["fitting_seed"],
                    direction="second minus first fitting stream",
                    **_difference_summary(values[:, second]-values[:, first], recipe["alpha"])))
        fit_means = values[:, indices, :].mean(axis=0)
        within_se = values[:, indices, :].std(axis=0, ddof=1)/math.sqrt(recipe["test_replicates"])
        between = fit_means.std(axis=0, ddof=1)
        within = np.median(within_se, axis=0)
        spread.append(dict(train_samples=n, fitting_seeds=recipe["fitting_seeds"],
            mean_scores_by_fitting_stream=fit_means.tolist(),
            between_fitting_stream_standard_deviation=between.tolist(),
            median_within_fit_test_stream_standard_error=within.tolist(),
            between_sd_to_median_test_se=[float(a/b) if b > 0 else None for a, b in zip(between, within)],
            mean_score_range=np.stack([fit_means.min(axis=0), fit_means.max(axis=0)], axis=-1).tolist(),
            scope="descriptive spread of fitting-stream means under the same held-out streams; shared evaluations are correlated, not independent across fits; three fits do not establish equivalence"))
    reference_report = None
    if reference is not None:
        reference_report = dict(**{k: reference[k] for k in ("train_samples", "ridge", "source_sha256", "weights_sha256")},
            precision=summarize_scores(recipe["taus"], values[:, -1, :], recipe["threshold"],
                primary_tau=recipe["primary_tau"], alpha=recipe["alpha"]),
            scope="original archived readout evaluated on the diagnostic's shared held-out streams; separate from the independent fitting-stream replication")
    return dict(contract=CONTRACT, status="complete", numerical_resolved=True, recipe=recipe,
        optimizer_updates=0, origin_model_sha256=fingerprint, model_sha256_after=fingerprint,
        fits=fits, reference_readout=reference_report,
        paired_sample_budget_effects=paired, fitting_stream_spread=spread,
        paired_fitting_stream_contrasts=fitting_contrasts,
        evaluation_state_statistics=progress["evaluation_state_statistics"],
        zero_predictor_replicate_scores=progress["zero_scores"], history_sha256=progress["history_hashes"],
        raw_training_chunks=progress["all_train_chunks"], evaluation_chunk_summaries=progress["evaluation_chunks"],
        rng_namespace="SeedSequence([independent_seed,79400000,fit_or_evaluation,stream,history_or_body]); network seed unused",
        interpretation="measurement sensitivity on this frozen checkpoint; no automatic sample-budget change, ridge selection, significance promise or fresh-network inference",
        joint_evaluation="one backbone forward pass per evaluation stream, reused by all fitting streams and sample budgets",
        interval_scope="per-fit test-stream intervals condition on the fitted readout; fitting-stream spread is separately reported and is not covered by those intervals")


def run_readout_sensitivity(state, cfg, settings, job):
    """Measure all refits incrementally through the caller's locked AuditJob.

    Each forward chunk and fitted stream is committed. Interrupted uncommitted
    work may replay; observed numerical failures are terminal. Raw training
    features are compressed, and held-out features are reduced chunk by chunk.
    """
    recipe = measurement_settings(cfg, settings)
    fingerprint = model_fingerprint(state["model"])
    reference = None
    if state.get("reference_readout") is not None:
        reference = dict(state["reference_readout"])
        weights = np.asarray(reference["weights"], dtype=float)
        if weights.ndim != 2 or weights.shape[1] != len(recipe["taus"]) or not np.isfinite(weights).all():
            raise ValueError("invalid reference readout weights")
        if float(reference["ridge"]) != recipe["ridge"]:
            raise ValueError("reference readout ridge differs from the fixed penalty")
        reference["train_samples"] = _integer(reference["train_samples"], "reference train_samples", 4)
        reference["weights"] = weights
        reference["weights_sha256"] = hashlib.sha256(str(weights.shape).encode()+weights.tobytes()).hexdigest()
        reference["source_sha256"] = str(reference["source_sha256"])
    reference_identity = None if reference is None else {k: reference[k] for k in ("train_samples", "ridge", "source_sha256", "weights_sha256")}
    identity = hashlib.sha256(json.dumps(dict(contract=CONTRACT, recipe=recipe,
        model_sha256=fingerprint, reference_readout=reference_identity), sort_keys=True).encode()).hexdigest()
    if job.state and job.state.get("identity_hash") != identity:
        raise ValueError("readout sensitivity resume recipe or checkpoint differs")
    if "result" in job.state:
        return copy.deepcopy(job.state["result"])
    if not job.state:
        job.state.update(identity_hash=identity, progress=dict(fits=[], weights=[],
            replicate_scores=[], zero_scores=[], history_hashes={}, all_train_chunks=[],
            evaluation_chunks=[], evaluation_state_statistics=[]))
        _start_stream(job.state["progress"], recipe, "fit", 0)
        job.commit()
    progress = job.state["progress"]
    model = state["model"]
    previous_mode = model.training
    model.eval()
    try:
        import torch
        tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        last_log = time.monotonic()
        while progress["mode"] != "done":
            seed, role, stream = _stream_identity(recipe, progress)
            if progress["phase"] == "warmup":
                history = input_rng(seed, role, stream, 0).standard_normal(
                    (recipe["history_steps"], recipe["input_dim"])).astype(np.float32)
                warmup = history[-recipe["warmup_input_steps"]:]
                while progress["cursor"] < len(warmup):
                    stop = min(len(warmup), progress["cursor"]+recipe["chunk_steps"])
                    _, progress["hidden"] = _features(state, warmup[progress["cursor"]:stop], progress["hidden"], keep=False)
                    progress["cursor"] = stop
                    job.commit()
                    if time.monotonic()-last_log >= 30:
                        print(f"readout sensitivity role={role} stream={progress['stream_index']} warmup={stop}/{len(warmup)}", flush=True)
                        last_log = time.monotonic()
                progress.update(phase="scored", cursor=0)
                job.commit()
            rng = input_rng(seed, role, stream, 1)
            rng.bit_generator.state = progress["body_rng"]
            count = max(recipe["train_samples"]) if role == "fit" else recipe["test_samples"]
            weights = (np.concatenate(progress["weights"] + ([] if reference is None else [reference["weights"]]), axis=1)
                       if role == "evaluation" else None)
            while progress["cursor"] < count:
                start, stop = progress["cursor"], min(count, progress["cursor"]+recipe["chunk_steps"])
                inputs = rng.standard_normal((stop-start, recipe["input_dim"])).astype(np.float32)
                targets, next_target = _targets(inputs, recipe["taus"], progress["target_state"])
                features, next_hidden = _features(state, inputs, progress["hidden"])
                name = f"{role}{progress['stream_index']:03d}_{start:09d}_{stop:09d}.npz"
                if role == "fit":
                    parameter = next(model.parameters())
                    raw_dtype = np.float32 if parameter.dtype == torch.float32 else np.float64
                    job.save_npz(name, features=features.astype(raw_dtype), targets=targets, inputs=inputs)
                    progress["train_chunks"].append(name)
                    progress["all_train_chunks"].append(name)
                else:
                    predictions = _finite(features @ weights, "held-out predictions").reshape(
                        len(features), len(progress["fits"])+(reference is not None), len(recipe["taus"]))
                    squared = _finite((predictions-targets[:, None, :])**2, "held-out squared errors")
                    sums, squares = features[:, :-1].sum(axis=0), (features[:, :-1]**2).sum(axis=0)
                    if progress["sse"] is None:
                        progress["sse"] = np.zeros_like(squared[0])
                        progress["feature_sum"], progress["feature_square_sum"] = np.zeros_like(sums), np.zeros_like(squares)
                    chunk_sse, zero_sse = squared.sum(axis=0), (targets**2).sum(axis=0)
                    progress["sse"] += chunk_sse
                    progress["zero_sse"] += zero_sse
                    progress["feature_sum"] += sums
                    progress["feature_square_sum"] += squares
                    job.save_npz(name, squared_error_sum=chunk_sse, zero_predictor_squared_error_sum=zero_sse,
                        feature_sum=sums, feature_square_sum=squares, target_sum=targets.sum(axis=0),
                        sample_count=np.asarray(len(features)), input_sha256=np.asarray(hashlib.sha256(inputs.tobytes()).hexdigest()))
                    progress["evaluation_chunks"].append(name)
                progress.update(cursor=stop, hidden=next_hidden, target_state=next_target, body_rng=rng.bit_generator.state)
                job.commit()
                if time.monotonic()-last_log >= 30:
                    print(f"readout sensitivity role={role} stream={progress['stream_index']} steps={stop}/{count}", flush=True)
                    last_log = time.monotonic()
            if role == "fit":
                _fit_readouts(progress, recipe, job)
                if progress["stream_index"]+1 < len(recipe["fitting_seeds"]):
                    _start_stream(progress, recipe, "fit", progress["stream_index"]+1)
                else:
                    _start_stream(progress, recipe, "evaluation", 0)
            else:
                variances = np.asarray(kernel_reference_variances(recipe["taus"]))
                progress["replicate_scores"].append(_finite(1-progress["sse"]/count/variances, "held-out scores").tolist())
                progress["zero_scores"].append((1-progress["zero_sse"]/count/variances).tolist())
                means = progress["feature_sum"]/count
                variance = np.maximum(0., progress["feature_square_sum"]/count-means**2)
                name = f"evaluation{progress['stream_index']:03d}_state_statistics.npz"
                job.save_npz(name, feature_means=means, feature_variances=variance)
                progress["evaluation_state_statistics"].append(dict(stream=progress["stream_index"], artifact=name,
                    feature_mean_rms=float(np.sqrt(np.mean(means**2))), mean_feature_variance=float(variance.mean())))
                if progress["stream_index"]+1 < recipe["test_replicates"]:
                    _start_stream(progress, recipe, "evaluation", progress["stream_index"]+1)
                else:
                    progress["mode"] = "done"
            job.commit()
        if model_fingerprint(model) != fingerprint:
            raise RuntimeError("readout sensitivity changed frozen backbone weights")
        job.state["result"] = _report(progress, recipe, fingerprint, reference)
        job.commit()
        return copy.deepcopy(job.state["result"])
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        if model_fingerprint(model) != fingerprint:
            raise RuntimeError("readout sensitivity changed frozen backbone weights") from exc
        # If interruption precedes the terminal receipt, AuditJob detects this
        # forensic marker and refuses to replay an observed numerical failure.
        job.save_npz("numerical_failure.npz", failure=np.asarray(str(exc)),
            mode=np.asarray(progress.get("mode", "unknown")),
            phase=np.asarray(progress.get("phase", "unknown")),
            cursor=np.asarray(progress.get("cursor", 0)),
            hidden=np.asarray(progress["hidden"]) if progress.get("hidden") is not None else np.empty(0))
        job.state["result"] = dict(contract=CONTRACT, status="numerical_failure", numerical_resolved=False,
            recipe=recipe, optimizer_updates=0, origin_model_sha256=fingerprint, model_sha256_after=fingerprint,
            failure=str(exc), mode=progress.get("mode"), stream_index=progress.get("stream_index"),
            phase=progress.get("phase"), cursor=progress.get("cursor"),
            completed_evaluation_streams=len(progress["replicate_scores"]), no_retry=True,
            partial_streams_not_used_for_precision=True)
        job.commit()
        return copy.deepcopy(job.state["result"])
    finally:
        model.train(previous_mode)
        if "tf32" in locals():
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
