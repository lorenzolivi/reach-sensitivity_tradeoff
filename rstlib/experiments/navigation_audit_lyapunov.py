"""Resumable, forward-only Lyapunov measurements on frozen Exp2 networks.

The convergence labels below are finite-trajectory diagnostics, not a proof of
an asymptotic exponent or a confidence interval. Independent tangent directions
share each input trajectory, so only input trajectories count as replicates.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from rstlib.experiments import rnn_navigation as runtime
from rstlib.experiments.navigation_matched_spectrum import CONTRACT, spectrum_settings, summarize_rates


_PHASES = ("state_washout", "tangent_warmup", "score")


def _settings(settings):
    result = dict(dtype=str(settings.get("dtype", "float64")),
        trajectories=int(settings.get("trajectories", 4)),
        tangent_orientations=int(settings.get("tangent_orientations", settings.get("orientations", 2))),
        state_washout=int(settings.get("state_washout", 8192)),
        tangent_warmup=int(settings.get("tangent_warmup", 8192)),
        scored_steps=int(settings.get("scored_steps", 131072)),
        block_steps=int(settings.get("block_steps", 8192)),
        chunk_steps=int(settings.get("chunk_steps", 1024)),
        checkpoint_chunks=int(settings.get("checkpoint_chunks", 1)),
        absolute_tolerance=float(settings.get("absolute_tolerance", 1e-6)),
        relative_tolerance=float(settings.get("relative_tolerance", .05)),
        sign_margin=float(settings.get("sign_margin", settings.get("absolute_tolerance", 1e-6))))
    result["checkpoints"] = sorted(set(int(x) for x in settings.get("checkpoints", [])
                                       if 0 < int(x) <= result["scored_steps"]))
    if result["dtype"] not in ("float32", "float64"):
        raise ValueError("Lyapunov audit dtype must be float32 or float64")
    for key in ("trajectories", "tangent_orientations", "scored_steps", "block_steps",
                "chunk_steps", "checkpoint_chunks"):
        if result[key] < 1:
            raise ValueError(f"Lyapunov audit {key} must be positive")
    if result["tangent_orientations"] < 2:
        raise ValueError("Lyapunov audit needs at least two paired tangent orientations")
    for key in ("state_washout", "tangent_warmup"):
        if result[key] < 0:
            raise ValueError(f"Lyapunov audit {key} must be nonnegative")
    for key in ("absolute_tolerance", "relative_tolerance", "sign_margin"):
        if not math.isfinite(result[key]) or result[key] < 0:
            raise ValueError(f"Lyapunov audit {key} must be finite and nonnegative")
    if result["absolute_tolerance"] == result["relative_tolerance"] == 0:
        raise ValueError("Lyapunov audit needs a nonzero drift tolerance")
    return result


def _rng(seed, role, trajectory):
    """Independent roles; draws are quantized once before either precision run."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(role), int(trajectory)]))


def _mean_by_trajectory(logs):
    return logs.mean(axis=(0, 2), dtype=np.float64)


def _replicate_se(values):
    return float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else None


def _at_checkpoint(logs, count, settings):
    """Compare disjoint late portions, cumulative doubling, and paired tangents."""
    values = logs[:count]
    cumulative = _mean_by_trajectory(values)
    half, quarter = count // 2, count // 4
    block = settings["block_steps"]
    enough = count >= 4 * block and quarter > 0
    late = values[half:]
    late_trajectories = _mean_by_trajectory(late)
    estimate = float(late_trajectories.mean())
    tolerance = max(settings["absolute_tolerance"], settings["relative_tolerance"] * abs(estimate))
    direction_means = late.mean(axis=0, dtype=np.float64)
    orientation_spread = float(np.max(np.ptp(direction_means, axis=1)))
    doubling = (float(np.max(np.abs(cumulative - _mean_by_trajectory(values[:half]))))
                if half else None)
    late_drift = (float(np.max(np.abs(_mean_by_trajectory(values[half:count - quarter])
                                     - _mean_by_trajectory(values[count - quarter:]))))
                  if quarter else None)
    complete_blocks = count // block
    late_blocks = [values[(index * block):((index + 1) * block)]
                   for index in range(max(0, complete_blocks - 4), complete_blocks)]
    block_means = [_mean_by_trajectory(part) for part in late_blocks]
    block_drift = (float(np.max(np.abs(np.mean(block_means[-2:], axis=0)
                                      - np.mean(block_means[-4:-2], axis=0))))
                   if len(block_means) >= 4 else None)
    checks = dict(enough_late_blocks=bool(enough),
                  disjoint_late_drift=late_drift is not None and late_drift <= tolerance,
                  disjoint_block_drift=block_drift is not None and block_drift <= tolerance,
                  cumulative_doubling_drift=doubling is not None and doubling <= tolerance,
                  paired_orientation_alignment=orientation_spread <= tolerance)
    converged = all(checks.values())
    standard_error = _replicate_se(late_trajectories)
    radius = max([orientation_spread, 2 * standard_error if standard_error is not None else 0.]
                 + [x for x in (late_drift, block_drift, doubling) if x is not None])
    margin = settings["sign_margin"]
    if not converged:
        sign = "unresolved"
    elif estimate + radius < -margin:
        sign = "negative_diagnostic"
    elif estimate - radius > margin:
        sign = "positive_diagnostic"
    elif abs(estimate) + radius <= margin:
        sign = "within_margin_diagnostic"
    else:
        sign = "unresolved"
    return dict(scored_steps=count, cumulative_exponent=float(cumulative.mean()),
        cumulative_trajectory_exponents=cumulative.tolist(),
        late_exponent=estimate, late_trajectory_exponents=late_trajectories.tolist(),
        late_orientation_exponents=direction_means.tolist(), late_standard_error=standard_error,
        tolerance=tolerance, late_disjoint_drift=late_drift, late_block_drift=block_drift,
        cumulative_doubling_drift=doubling, paired_orientation_spread=orientation_spread,
        convergence_checks=checks, converged=converged, sign_resolution=sign,
        diagnostic_radius=radius, sign_margin=margin)


def _summary(job, settings, spectrum_config=None):
    state = job.state
    chunks = []
    rate_chunks = []
    rate_sum = np.zeros_like(state["rate_sums"])
    clip_counts = np.zeros_like(state["gate_clip_counts"])
    expected_start = 0
    for chunk in state["score_chunks"]:
        if chunk["start"] != expected_start:
            raise ValueError("Lyapunov lognorm archive has a cursor gap")
        with np.load(Path(job.directory) / chunk["name"], allow_pickle=False) as saved:
            logs = saved["lognorms"]
            rates = saved["rate_sums"]
            clips = saved["gate_clip_counts"]
            if (saved["start"].item() != chunk["start"] or saved["stop"].item() != chunk["stop"]):
                raise ValueError("Lyapunov archive cursor metadata differs")
        if logs.shape != (chunk["stop"] - chunk["start"], settings["trajectories"],
                          settings["tangent_orientations"]) or not np.isfinite(logs).all():
            raise ValueError("Lyapunov lognorm archive has an invalid shape or values")
        chunks.append(logs)
        if (rates.shape != state["rate_sums"].shape or rates.dtype != np.float64
                or not np.isfinite(rates).all() or (rates <= 0).any()
                or clips.shape != clip_counts.shape or (clips < 0).any()):
            raise ValueError("Lyapunov matched rate archive has invalid shape or values")
        rate_chunks.append((chunk["start"], chunk["stop"], rates, clips))
        rate_sum += rates
        clip_counts += clips
        expected_start = chunk["stop"]
    if expected_start != settings["scored_steps"]:
        raise ValueError("Lyapunov lognorm archive does not cover the planned scored steps")
    logs = np.concatenate(chunks, axis=0)
    if not np.allclose(logs.sum(axis=0), state["log_sums"], rtol=1e-12, atol=1e-12):
        raise ValueError("Lyapunov lognorm archive disagrees with checkpoint sums")
    if not np.array_equal(rate_sum, state["rate_sums"]):
        raise ValueError("Lyapunov matched rate archive disagrees with checkpoint sums")
    if not np.array_equal(clip_counts, state["gate_clip_counts"]):
        raise ValueError("Lyapunov gate clipping archive disagrees with checkpoint counts")
    points = sorted(set(settings["checkpoints"] + [settings["scored_steps"]]))
    convergence = [_at_checkpoint(logs, count, settings) for count in points]
    for point in convergence:
        stop = point["scored_steps"]
        start = stop // 2
        matched_sums = np.zeros_like(rate_sum)
        matched_clips = np.zeros_like(clip_counts)
        expected = start
        for left, right, sums, clips in rate_chunks:
            if right <= start or left >= stop:
                continue
            if left != expected or right > stop:
                raise ValueError("matched rates do not align with the exponent late window")
            matched_sums += sums
            matched_clips += clips
            expected = right
        if expected != stop:
            raise ValueError("matched rates do not cover the exponent late window")
        report, arrays = summarize_rates(matched_sums, start, stop,
            point["late_trajectory_exponents"], spectrum_config)
        name = f"matched_spectrum_{stop:09d}.npz"
        job.save_npz(name, **arrays, gate_clip_counts=matched_clips)
        report.update(arrays_file=name,
            gate_clip_counts=matched_clips.tolist(),
            gate_clip_columns=["at_or_below_float64_epsilon", "at_or_above_one_minus_float64_epsilon"],
            gate_clipping="float64_epsilon_endpoints_only; nonfinite_or_outside_unit_interval_is_terminal")
        point["matched_spectrum"] = report
    blocks = []
    width = settings["block_steps"]
    for start in range(0, len(logs), width):
        part = logs[start:start + width]
        trajectory = _mean_by_trajectory(part)
        blocks.append(dict(start=start, stop=start + len(part), complete=len(part) == width,
            exponent=float(trajectory.mean()), trajectory_exponents=trajectory.tolist(),
            orientation_exponents=part.mean(axis=0).tolist(), standard_error=_replicate_se(trajectory)))
    trajectory = _mean_by_trajectory(logs)
    final = convergence[-1]
    return dict(status="measured", dtype=settings["dtype"],
        exponent=float(trajectory.mean()), standard_error=_replicate_se(trajectory),
        trajectory_exponents=trajectory.tolist(), late_exponent=final["late_exponent"],
        matched_spectrum=final["matched_spectrum"],
        converged=final["converged"], sign_resolution=final["sign_resolution"],
        convergence=convergence, blocks=blocks,
        convergence_scope="finite_trajectory_diagnostic_not_asymptotic_certification",
        sign_scope="drift_orientation_and_two_SE_envelope_not_a_confidence_interval",
        replicate_unit="independent_input_trajectory_tangents_paired_within_trajectory",
        input_convention="conditional_iid_standard_normal_float32_canonical_values_exactly_promoted_in_float64",
        input_chunks=state["input_chunks"], initial_tangent_sha256=state["initial_tangent_sha256"],
        jacobian="exact_trained_diag_gate_with_physical_gate_floor",
        renormalization="every_step_after_separate_state_washout", settings=settings,
        score_chunks=state["score_chunks"], optimizer_updates=0)


def run_lyapunov(model, settings: dict, seed: int, job, *, spectrum_config=None) -> dict:
    """Measure one precision mode, with incremental logs and resumable cursors.

    ``job.commit()`` must durably save ``job.state``. ``job.save_npz`` atomically
    saves a named compressed array file in ``job.directory`` and registers its
    hash. The caller owns locking, model/source identity and artifact checking.
    """
    cfg = _settings(settings)
    spectrum_cfg = spectrum_settings(spectrum_config)
    torch = runtime.shared._torch()
    dtype, device = model.gate_logit.dtype, model.gate_logit.device
    if dtype != getattr(torch, cfg["dtype"]):
        raise ValueError("Lyapunov model dtype differs from the requested precision")
    for name in ("w_gate", "u_gate", "w_in", "w_rec", "bias"):
        value = getattr(model, name)
        if value.dtype != dtype or value.device != device:
            raise ValueError(f"Lyapunov model tensor {name} has an inconsistent dtype or device")
    n, directions, hidden_size = cfg["trajectories"], cfg["tangent_orientations"], int(model.hidden_size)
    identity = dict(settings=cfg, seed=int(seed), hidden_size=hidden_size, input_dim=int(model.input_dim),
                    matched_spectrum_contract=CONTRACT, spectrum_config=spectrum_cfg)
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    state = job.state
    if "identity_hash" in state and state["identity_hash"] != identity_hash:
        raise ValueError("Lyapunov audit settings changed across resume")
    if "result" in state:
        return state["result"]
    if "identity_hash" not in state:
        initial = np.stack([_rng(seed, 4096, index).standard_normal((directions, hidden_size))
                            for index in range(n)])
        initial /= np.linalg.norm(initial, axis=2, keepdims=True)
        # Both precision modes start from exactly the same represented vector.
        initial = initial.astype(np.float32)
        state.update(identity_hash=identity_hash, phase="state_washout", phase_step=0,
            hidden=np.zeros((n * directions, hidden_size)), tangent=initial.reshape(n * directions, hidden_size),
            log_sums=np.zeros((n, directions), dtype=np.float64), input_chunks=[], score_chunks=[], chunks=0,
            rate_sums=np.zeros((n, hidden_size), dtype=np.float64),
            gate_clip_counts=np.zeros((n, 2), dtype=np.int64),
            initial_tangent_sha256=hashlib.sha256(initial.tobytes()).hexdigest(),
            rng_states={phase: [_rng(seed, 8192 + role, index).bit_generator.state for index in range(n)]
                        for role, phase in enumerate(_PHASES)})
        job.commit()
    hidden = torch.as_tensor(state["hidden"], dtype=dtype, device=device)
    tangent = torch.as_tensor(state["tangent"], dtype=dtype, device=device)
    lengths = dict(state_washout=cfg["state_washout"], tangent_warmup=cfg["tangent_warmup"],
                   score=cfg["scored_steps"])
    last_progress = time.monotonic()
    # Every late window is an exact union of stored chunks, including odd
    # checkpoints and chunk widths not dividing their halfway boundaries.
    points = set(cfg["checkpoints"] + [cfg["scored_steps"]])
    score_boundaries = sorted({point for point in points} | {point // 2 for point in points})

    def failure(reason, phase, step, arrays):
        job.save_npz("numerical_failure.npz", **arrays)
        state["result"] = dict(status="numerical_failure", reason=reason, phase=phase,
            attempted_phase_step=int(step), converged=False, sign_resolution="unresolved",
            exponent=None, standard_error=None, trajectory_exponents=[], optimizer_updates=0,
            dtype=cfg["dtype"], settings=cfg, retry_policy="terminal_no_automatic_retry")
        job.commit()
        return state["result"]

    with torch.no_grad():
        while state["phase"] != "complete":
            phase, cursor = state["phase"], int(state["phase_step"])
            if cursor == lengths[phase]:
                next_index = _PHASES.index(phase) + 1
                state["phase"] = _PHASES[next_index] if next_index < len(_PHASES) else "complete"
                state["phase_step"] = 0
                job.commit()
                continue
            count = min(cfg["chunk_steps"], lengths[phase] - cursor)
            if phase == "score":
                next_boundary = next(boundary for boundary in score_boundaries if boundary > cursor)
                count = min(count, next_boundary - cursor)
            generators = []
            for saved_rng in state["rng_states"][phase]:
                generator = np.random.default_rng()
                generator.bit_generator.state = saved_rng
                generators.append(generator)
            inputs = np.stack([generator.standard_normal((count, int(model.input_dim)))
                               for generator in generators], axis=1).astype(np.float32)
            # A double run exactly promotes these values; its input is not a
            # differently rounded version of the underlying normal draw.
            input_hash = hashlib.sha256(inputs.tobytes()).hexdigest()
            on_device = torch.as_tensor(np.repeat(inputs, directions, axis=1), dtype=dtype, device=device)
            logs = torch.empty((count, n * directions), dtype=torch.float64, device=device) if phase == "score" else None
            if phase == "score":
                rate_sums = torch.zeros((n, hidden_size), dtype=torch.float64, device=device)
                gate_clips = torch.zeros((n, 2), dtype=torch.int64, device=device)
                invalid_gate = torch.zeros((), dtype=torch.bool, device=device)
                orientation_gate_difference = torch.zeros((), dtype=torch.float64, device=device)
            for offset in range(count):
                if phase == "score":
                    updated, propagated, gates = runtime._diag_gate_step(
                        model, hidden, on_device[offset], tangent, return_gate=True)
                    gates = gates.reshape(n, directions, hidden_size).double()
                    invalid_gate |= (~torch.isfinite(gates) | (gates < 0) | (gates > 1)).any()
                    first = gates[:, 0, :]
                    orientation_gate_difference = torch.maximum(orientation_gate_difference,
                        (gates - first[:, None, :]).abs().max())
                    eps = np.finfo(np.float64).eps
                    gate_clips[:, 0] += (first <= eps).sum(dim=1)
                    gate_clips[:, 1] += (first >= 1 - eps).sum(dim=1)
                    rate_sums += -torch.log1p(-torch.clamp(first, min=eps, max=1 - eps))
                else:
                    updated, propagated = runtime._diag_gate_step(model, hidden, on_device[offset], tangent)
                if not bool(torch.isfinite(updated).all()):
                    return failure("nonfinite_hidden_state", phase, cursor + offset,
                                   dict(hidden=updated.cpu().numpy(), tangent=propagated.cpu().numpy()))
                if phase != "state_washout":
                    norms = torch.linalg.vector_norm(propagated, dim=1)
                    if (not bool(torch.isfinite(propagated).all()) or not bool(torch.isfinite(norms).all())
                            or bool((norms <= 0).any())):
                        return failure("nonfinite_or_zero_tangent", phase, cursor + offset,
                                       dict(hidden=updated.cpu().numpy(), tangent=propagated.cpu().numpy(),
                                            norms=norms.cpu().numpy()))
                    tangent = propagated / norms[:, None]
                    if phase == "score":
                        logs[offset] = torch.log(norms).double()
                hidden = updated
                now = time.monotonic()
                if now - last_progress >= 30:
                    print(f"lyapunov dtype={cfg['dtype']} phase={phase} "
                          f"steps={cursor + offset + 1}/{lengths[phase]}", flush=True)
                    last_progress = now
            if phase == "score":
                if bool(invalid_gate) or not bool(torch.isfinite(rate_sums).all()):
                    return failure("nonfinite_or_out_of_range_gate", phase, cursor + count - 1,
                                   dict(gates=gates.cpu().numpy(), rate_sums=rate_sums.cpu().numpy()))
                if float(orientation_gate_difference) != 0.:
                    return failure("paired_tangents_do_not_share_identical_gates", phase, cursor + count - 1,
                                   dict(gates=gates.cpu().numpy(),
                                        maximum_difference=orientation_gate_difference.cpu().numpy()))
                chunk_logs = logs.cpu().numpy().reshape(count, n, directions)
                chunk_rates = rate_sums.cpu().numpy()
                chunk_clips = gate_clips.cpu().numpy()
                name = f"lognorm_{cursor:09d}_{cursor + count:09d}.npz"
                job.save_npz(name, lognorms=chunk_logs,
                             rate_sums=chunk_rates, gate_clip_counts=chunk_clips,
                             start=np.asarray(cursor), stop=np.asarray(cursor + count),
                             canonical_input_sha256=np.asarray(input_hash))
                state["score_chunks"].append(dict(name=name, start=cursor, stop=cursor + count))
                state["log_sums"] += chunk_logs.sum(axis=0)
                state["rate_sums"] += chunk_rates
                state["gate_clip_counts"] += chunk_clips
            state["input_chunks"].append(dict(phase=phase, start=cursor, stop=cursor + count, sha256=input_hash))
            state["rng_states"][phase] = [generator.bit_generator.state for generator in generators]
            state["phase_step"] = cursor + count
            state["hidden"] = hidden.cpu().numpy().copy()
            state["tangent"] = tangent.cpu().numpy().copy()
            state["chunks"] += 1
            if state["chunks"] % cfg["checkpoint_chunks"] == 0 or state["phase_step"] == lengths[phase]:
                job.commit()
    state["result"] = _summary(job, cfg, spectrum_cfg)
    job.commit()
    return state["result"]
