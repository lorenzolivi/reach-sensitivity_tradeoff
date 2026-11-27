"""Incremental sample-budget sweep on an unchanged frozen checkpoint.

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
from rstlib.experiments.navigation_audit_reach import _features as _plain_features, _targets, summarize_scores
from rstlib.experiments.navigation_matched_spectrum import fit_spectrum, spectrum_settings
from rstlib.experiments.rnn_navigation import model_fingerprint


CONTRACT = "frozen_checkpoint_nested_sample_budget_scaling_with_matched_spectrum"
RNG_NAMESPACE = 79500000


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
                    hidden=None, train_chunks=[], sse=None, rate_sum=None, feature_sum=None,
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
        rng_namespace="SeedSequence([independent_seed,79500000,fit_or_evaluation,stream,history_or_body]); network seed unused",
        interpretation="measurement sensitivity on this frozen checkpoint; no automatic sample-budget change, ridge selection, significance promise or fresh-network inference",
        joint_evaluation="one backbone forward pass per evaluation stream, reused by all fitting streams and sample budgets",
        interval_scope="per-fit test-stream intervals condition on the fitted readout; fitting-stream spread is separately reported and is not covered by those intervals")



def _features(state, values, hidden, *, collect_rates=False):
    """The same state map; gates and readout features share the scored window."""
    if not collect_rates:
        x, h = _plain_features(state, values, hidden)
        return x, h, None
    import torch
    model = state["model"]
    parameter = next(model.parameters())
    inputs = torch.from_numpy(values).to(device=state["device"], dtype=parameter.dtype)
    h = (torch.zeros((1, model.w_rec.shape[0]), device=state["device"], dtype=parameter.dtype)
         if hidden is None else torch.from_numpy(hidden).to(device=state["device"], dtype=parameter.dtype))
    rows = []
    rates = torch.zeros_like(h, dtype=torch.float64)
    with torch.no_grad():
        for value in inputs:
            current = value[None]
            gate = model.gate_from_logit(current @ model.w_gate.T + h @ model.u_gate.T + model.gate_logit)
            proposal = torch.tanh(current @ model.w_in.T + h @ model.w_rec.T + model.bias)
            h = (1. - gate) * h + gate * proposal
            rows.append(h)
            rates += -torch.log1p(-gate.double())
        states = torch.cat(rows, dim=0)
        if not bool(torch.isfinite(states).all()) or not bool(torch.isfinite(rates).all()) or bool((rates <= 0).any()):
            raise FloatingPointError("nonfinite scored features or gate rates")
    x = states.cpu().numpy().astype(float)
    return np.c_[x, np.ones(len(x))], h.cpu().numpy(), rates[0].cpu().numpy()


def _scaling_report(progress, recipe, fingerprint, reference, cfg, job):
    result = _report(progress, recipe, fingerprint, reference)
    values = np.asarray(progress["replicate_scores"], dtype=float)
    nf, nn = len(recipe["fitting_seeds"]), len(recipe["train_samples"])
    # Fit order is fitting stream, then nested N; tests are shared by all fits.
    score_array = values.reshape(len(values), nf, nn, len(recipe["taus"])).transpose(1, 2, 0, 3)
    training = np.asarray([row["training_scores"] for row in progress["fits"]]).reshape(nf, nn, -1)
    means = score_array.mean(axis=0)
    mean_reports = []
    for j, n in enumerate(recipe["train_samples"]):
        precision = summarize_scores(recipe["taus"], means[j], recipe["threshold"],
            primary_tau=recipe["primary_tau"], alpha=recipe["alpha"])
        precision["precision_scope"] = "conditional on this frozen backbone and the three realized fits; independent evaluation streams after averaging fit scores; excludes trained-seed and fit-ensemble uncertainty"
        mean_reports.append(dict(train_samples=n, fit_replicates=nf, precision=precision,
            mean_training_scores=training[:, j].mean(axis=0).tolist(),
            mean_training_minus_heldout_scores=(training[:, j].mean(axis=0)-means[j].mean(axis=0)).tolist(),
            between_fit_standard_deviation=score_array[:, j].mean(axis=1).std(axis=0, ddof=1).tolist()))
    paired = [dict(smaller_samples=recipe["train_samples"][j-1], larger_samples=n,
        **_difference_summary(means[j]-means[j-1], recipe["alpha"]))
        for j, n in enumerate(recipe["train_samples"]) if j]
    rates = np.asarray(progress["matched_rate_sums"], dtype=float)
    tau = recipe["test_samples"] / rates
    _finite(tau, "matched time scales")
    spectrum_cfg = spectrum_settings(cfg)
    trajectories = [dict(trajectory=j, fit=fit_spectrum(row, spectrum_cfg),
        tau_max=float(row.max()), tau_q99=float(np.quantile(row, .99)),
        empirical_log_tau_variance=float(np.var(np.log(row)))) for j, row in enumerate(tau)]
    matched = dict(pooled_fit=fit_spectrum(tau, spectrum_cfg), trajectories=trajectories,
        tau_max=float(tau.max()), tau_q99=float(np.quantile(tau, .99)),
        empirical_log_tau_variance=float(np.var(np.log(tau))),
        window_steps=recipe["test_samples"], warmup_input_steps=recipe["warmup_input_steps"],
        trajectory_count=len(tau), pooling="trajectory-by-neuron time scales after within-trajectory rate averaging",
        rate_convention="mean negative log1p of negative realized gate, accumulated in float64 on exactly the held-out scoring window",
        spectral_history="same long-drive history and scored inputs as reach; never substituted with reset-batch beta")
    job.save_npz("scores.npz", fit_scores=score_array, training_scores=training,
        taus=np.asarray(recipe["taus"]), budgets=np.asarray(recipe["train_samples"]),
        fitting_seeds=np.asarray(recipe["fitting_seeds"]), matched_tau=tau,
        matched_rate_sums=rates, model_sha256=np.asarray(fingerprint))
    result.update(mean_over_fits=mean_reports, paired_mean_budget_effects=paired,
        matched_spectrum=matched, arrays_artifact="scores.npz",
        expected_outcome="slower growth than the untruncated Gaussian-fluctuation bridge is plausible; finite window, readout bias and correlated samples remain competing explanations",
        interpretation="prospective calibration of a probe/learnability compatibility test; neither fresh-network evidence nor quantitative exchange-rate confirmation",
        inference_unit="one trained network; fitting and held-out streams are nested measurement replicates",
        sample_budget_definition="N contiguous fitting rows per readout; mean of three separate scores, not a 3N-sample fit; raw N is not assumed to count independent fluctuations",
        fixed_ridge_objective="sum squared errors plus N times ridge times squared non-intercept coefficients")
    return result


def run_scaling(state, cfg, settings, job):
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
        raise ValueError("readout scaling resume recipe or checkpoint differs")
    if "result" in job.state:
        return copy.deepcopy(job.state["result"])
    if not job.state:
        job.state.update(identity_hash=identity, progress=dict(fits=[], weights=[],
            replicate_scores=[], zero_scores=[], history_hashes={}, all_train_chunks=[],
            evaluation_chunks=[], evaluation_state_statistics=[], matched_rate_sums=[]))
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
                    _, progress["hidden"] = _plain_features(state, warmup[progress["cursor"]:stop], progress["hidden"], keep=False)
                    progress["cursor"] = stop
                    job.commit()
                    if time.monotonic()-last_log >= 30:
                        print(f"readout scaling role={role} stream={progress['stream_index']} warmup={stop}/{len(warmup)}", flush=True)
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
                features, next_hidden, chunk_rates = _features(state, inputs, progress["hidden"], collect_rates=role == "evaluation")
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
                    progress["rate_sum"] = chunk_rates if progress["rate_sum"] is None else progress["rate_sum"] + chunk_rates
                    progress["feature_sum"] += sums
                    progress["feature_square_sum"] += squares
                    job.save_npz(name, inputs=inputs, targets=targets, rate_sum=chunk_rates, squared_error_sum=chunk_sse, zero_predictor_squared_error_sum=zero_sse,
                        feature_sum=sums, feature_square_sum=squares, target_sum=targets.sum(axis=0),
                        sample_count=np.asarray(len(features)), input_sha256=np.asarray(hashlib.sha256(inputs.tobytes()).hexdigest()))
                    progress["evaluation_chunks"].append(name)
                progress.update(cursor=stop, hidden=next_hidden, target_state=next_target, body_rng=rng.bit_generator.state)
                job.commit()
                if time.monotonic()-last_log >= 30:
                    print(f"readout scaling role={role} stream={progress['stream_index']} steps={stop}/{count}", flush=True)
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
                progress["matched_rate_sums"].append(progress["rate_sum"])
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
            raise RuntimeError("readout scaling changed frozen backbone weights")
        job.state["result"] = _scaling_report(progress, recipe, fingerprint, reference, cfg, job)
        job.commit()
        return copy.deepcopy(job.state["result"])
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        if model_fingerprint(model) != fingerprint:
            raise RuntimeError("readout scaling changed frozen backbone weights") from exc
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
