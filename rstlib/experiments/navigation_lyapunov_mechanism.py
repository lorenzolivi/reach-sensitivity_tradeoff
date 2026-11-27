"""Driven tangent-channel diagnostics on one unchanged frozen state trajectory.

The three reduced cocycles are diagnostic matrix products along the full model's
trajectory. They are not Lyapunov exponents of separately modified networks,
and differences between their exponents are not additive causal contributions.
Only chunk sufficient statistics are retained; no per-step hidden states or
tangent histories are needed for the saved-data analysis.
"""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np

from rstlib.experiments import rnn_navigation as runtime
from rstlib.experiments.navigation_audit_lyapunov import _rng, _settings
from rstlib.experiments.navigation_matched_spectrum import spectrum_settings, summarize_rates

CONTRACT = "exp2_driven_tangent_channels_same_frozen_state_trajectory"
CHANNELS = ("full", "retention", "retention_recurrent", "retention_gate_feedback")
PHASES = ("state_washout", "tangent_warmup", "score")


def model_identity(model):
    """Pin every state/tangent tensor for direct API resumes as well as CLI jobs."""
    tensors = {}
    for name in ("gate_logit", "w_gate", "u_gate", "w_in", "w_rec", "bias"):
        value = getattr(model, name).detach().cpu().numpy()
        tensors[name] = dict(dtype=str(value.dtype), shape=list(value.shape),
                             sha256=hashlib.sha256(value.tobytes()).hexdigest())
    return dict(tensors=tensors, gate_floor=float(getattr(model, "gate_floor", 0.)),
                full_model_sha256=runtime.model_fingerprint(model) if hasattr(model, "state_dict") else None)


def step_components(model, hidden, current, tangents):
    """Return the shared state update and three exact JVP terms.

    ``hidden`` is [trajectory, neuron]; tangents can have any leading channel
    dimensions followed by [trajectory, orientation, neuron]. The hidden state
    is evaluated once, so diagnostic channels cannot change its drive or gates.
    """
    torch = runtime.shared._torch()
    logits = current @ model.w_gate.T + hidden @ model.u_gate.T + model.gate_logit
    raw = torch.sigmoid(logits)
    floor = float(getattr(model, "gate_floor", 0.))
    gate = (model.gate_from_logit(logits) if hasattr(model, "gate_from_logit")
            else floor + (1 - floor) * raw)
    derivative = (1 - floor) * raw * (1 - raw)
    proposal = torch.tanh(current @ model.w_in.T + hidden @ model.w_rec.T + model.bias)
    # Insert the orientation axis; leading channel axes broadcast naturally.
    retention = (1 - gate[:, None, :]) * tangents
    recurrent = (gate * (1 - proposal.square()))[:, None, :] * (tangents @ model.w_rec.T)
    feedback = ((proposal - hidden) * derivative)[:, None, :] * (tangents @ model.u_gate.T)
    updated = (1 - gate) * hidden + gate * proposal
    return updated, gate, (retention, recurrent, feedback)


def propagate_channels(terms):
    torch = runtime.shared._torch()
    retention, recurrent, feedback = terms
    return torch.stack((retention[0] + recurrent[0] + feedback[0], retention[1],
                        retention[2] + recurrent[2], retention[3] + feedback[3]))


def _interval(chunks, start, stop, field):
    selected = [c for c in chunks if c["start"] >= start and c["stop"] <= stop]
    cursor = start
    total = None
    for chunk in selected:
        if chunk["start"] != cursor:
            raise ValueError("mechanism chunk statistics do not cover the requested window")
        value = chunk[field]
        total = value.copy() if total is None else total + value
        cursor = chunk["stop"]
    if cursor != stop or total is None:
        raise ValueError("mechanism chunk boundaries do not align with the requested window")
    return total / (stop - start)


def summarize_chunks(directory, chunk_index, cfg, spectrum_config=None):
    """Rebuild every measurement from compressed sufficient statistics."""
    chunks, cursor = [], 0
    n, orientations = cfg["trajectories"], cfg["tangent_orientations"]
    for item in chunk_index:
        if item["start"] != cursor:
            raise ValueError("mechanism score archive has a cursor gap")
        with np.load(Path(directory) / item["name"], allow_pickle=False) as saved:
            chunk = {key: saved[key].copy() for key in saved.files}
        for key in ("start", "stop"):
            if int(chunk[key]) != item[key]:
                raise ValueError("mechanism score chunk cursor disagrees with its index")
            chunk[key] = item[key]
        if (chunk["lognorm_sums"].shape != (len(CHANNELS), n, orientations)
                or chunk["rate_sums"].ndim != 2 or chunk["rate_sums"].shape[0] != n
                or chunk["tangent_mass_sums"].shape != (n, orientations, chunk["rate_sums"].shape[1])
                or chunk["participation_sums"].shape != (n, orientations)
                or chunk["gate_clip_counts"].shape != (n, 2)):
            raise ValueError("mechanism chunk statistics have an invalid shape")
        for key in ("lognorm_sums", "rate_sums", "tangent_mass_sums", "participation_sums"):
            if not np.isfinite(chunk[key]).all():
                raise ValueError("mechanism chunk statistics are nonfinite")
        if (chunk["rate_sums"] <= 0).any() or (chunk["tangent_mass_sums"] < 0).any():
            raise ValueError("invalid mechanism rate or tangent-mass statistics")
        if (chunk["gate_clip_counts"] < 0).any():
            raise ValueError("invalid mechanism gate-clipping counts")
        chunks.append(chunk)
        cursor = chunk["stop"]
    if cursor != cfg["scored_steps"]:
        raise ValueError("mechanism archive does not cover all planned scored steps")
    stop = cfg["scored_steps"]
    half, quarter, width = stop // 2, stop // 4, cfg["block_steps"]
    mean = _interval(chunks, 0, stop, "lognorm_sums")
    late = _interval(chunks, half, stop, "lognorm_sums")
    earlier_late = _interval(chunks, half, stop - quarter, "lognorm_sums")
    last_quarter = _interval(chunks, stop - quarter, stop, "lognorm_sums")
    first_half = _interval(chunks, 0, half, "lognorm_sums")
    blocks = []
    for start in range(0, stop, width):
        right = min(stop, start + width)
        block = _interval(chunks, start, right, "lognorm_sums")
        blocks.append(dict(start=start, stop=right, complete=right - start == width,
                           channel_orientation_exponents=block.tolist()))
    full_blocks = [b for b in blocks if b["complete"]]
    reports = {}
    for channel, name in enumerate(CHANNELS):
        trajectory = late[channel].mean(axis=1)
        estimate = float(trajectory.mean())
        tolerance = max(cfg["absolute_tolerance"], cfg["relative_tolerance"] * abs(estimate))
        orientation = float(np.ptp(late[channel], axis=1).max())
        late_drift = float(np.abs(earlier_late[channel].mean(axis=1) - last_quarter[channel].mean(axis=1)).max())
        doubling = float(np.abs(mean[channel].mean(axis=1) - first_half[channel].mean(axis=1)).max())
        block_drift = None
        if len(full_blocks) >= 4:
            final = np.asarray([b["channel_orientation_exponents"] for b in full_blocks[-4:]])
            block_drift = float(np.abs(final[-2:, channel].mean(axis=(0, 2)) -
                                      final[:2, channel].mean(axis=(0, 2))).max())
        checks = dict(enough_late_blocks=stop >= 4 * width,
                      disjoint_late_drift=late_drift <= tolerance,
                      disjoint_block_drift=block_drift is not None and block_drift <= tolerance,
                      paired_orientation_alignment=orientation <= tolerance,
                      cumulative_doubling_drift=doubling <= tolerance)
        reports[name] = dict(cumulative_exponent=float(mean[channel].mean()),
            late_exponent=estimate, late_trajectory_exponents=trajectory.tolist(),
            late_orientation_exponents=late[channel].tolist(),
            trajectory_standard_error=float(trajectory.std(ddof=1) / math.sqrt(n)),
            late_disjoint_drift=late_drift, late_block_drift=block_drift,
            paired_orientation_spread=orientation, cumulative_doubling_drift=doubling,
            tolerance=tolerance, convergence_checks=checks, converged=all(checks.values()),
            late_checks_pass=all(v for key, v in checks.items() if key != "cumulative_doubling_drift"),
            sign_of_late_estimate="negative" if estimate < 0 else "positive" if estimate > 0 else "zero")
    rate_sums = _interval(chunks, half, stop, "rate_sums") * (stop - half)
    matched, arrays = summarize_rates(rate_sums, half, stop,
        reports["full"]["late_trajectory_exponents"], spectrum_config)
    clip_counts = sum((c["gate_clip_counts"] for c in chunks if c["start"] >= half), np.zeros((n, 2), dtype=np.int64))
    matched.update(gate_clip_counts=clip_counts.tolist(),
        gate_clip_columns=["at_or_below_float64_epsilon", "at_or_above_one_minus_float64_epsilon"],
        gate_clipping="float64_epsilon_endpoints_only; nonfinite_or_outside_unit_interval_is_terminal")
    mass = _interval(chunks, half, stop, "tangent_mass_sums")
    participation = _interval(chunks, half, stop, "participation_sums")
    if not np.allclose(mass.sum(axis=2), 1., atol=1e-12, rtol=1e-12):
        raise ValueError("normalized tangent masses do not sum to one")
    slow = np.argsort(arrays["mu_by_trajectory"], axis=1, kind="stable")
    localization = []
    for trajectory in range(n):
        ordered = mass[trajectory][:, slow[trajectory]]
        localization.append(dict(trajectory=trajectory,
            mass_on_slowest_neuron=float(ordered[:, 0].mean()),
            mass_on_slowest_one_percent=float(ordered[:, :max(1, math.ceil(.01 * mass.shape[-1]))].sum(axis=1).mean()),
            mass_on_slowest_ten_percent=float(ordered[:, :max(1, math.ceil(.10 * mass.shape[-1]))].sum(axis=1).mean()),
            mean_effective_neuron_count=float(participation[trajectory].mean()),
            neuron_count=mass.shape[-1]))
    contrast = late[0].mean(axis=1) - late[1].mean(axis=1)
    result = dict(contract=CONTRACT, status="complete", optimizer_updates=0, settings=cfg,
        channels=reports, blocks=blocks, matched_spectrum=matched, localization=localization,
        full_minus_retention=dict(mean=float(contrast.mean()), trajectory_differences=contrast.tolist(),
            trajectory_standard_error=float(contrast.std(ddof=1) / math.sqrt(n))),
        interpretation="Only full is the frozen network conditional exponent. Reduced channels are diagnostic cocycles on the same driven trajectory; their differences are not additive causal effects.",
        convergence_scope="Finite-window late, block and orientation diagnostics; cumulative drift retained separately; no asymptotic certification or automatic crossing claim.",
        replicate_unit="independent_input_trajectory; tangent orientations and cocycles are paired",
        input_convention="iid_standard_normal_float32_canonical_values_promoted_exactly_to_float64",
        score_chunks=chunk_index)
    arrays.update(gate_clip_counts=clip_counts, full_tangent_mass_by_trajectory_orientation=mass,
                  full_effective_neuron_count_by_trajectory_orientation=participation)
    return result, arrays


def run_mechanism(model, settings, seed, job, *, spectrum_config=None):
    cfg = _settings(settings)
    if cfg["dtype"] != "float64" or cfg["trajectories"] < 2 or cfg["scored_steps"] < 4:
        raise ValueError("mechanism requires float64, at least two trajectories and four scored steps")
    cfg["checkpoints"] = []
    spectrum_cfg = spectrum_settings(spectrum_config)
    torch = runtime.shared._torch()
    dtype, device = model.gate_logit.dtype, model.gate_logit.device
    if dtype != torch.float64:
        raise ValueError("mechanism model dtype must be float64")
    for name in ("w_gate", "u_gate", "w_in", "w_rec", "bias"):
        if getattr(model, name).dtype != dtype or getattr(model, name).device != device:
            raise ValueError("mechanism model tensors have inconsistent dtype/device")
    n, orientations, hidden_size = cfg["trajectories"], cfg["tangent_orientations"], model.hidden_size
    identity = dict(contract=CONTRACT, settings=cfg, seed=int(seed), hidden_size=hidden_size,
                    input_dim=model.input_dim, spectrum_config=spectrum_cfg, model=model_identity(model))
    identity_hash = runtime._digest(identity)
    state = job.state
    if state.get("identity_hash", identity_hash) != identity_hash:
        raise ValueError("mechanism settings changed across resume")
    if "result" in state:
        return state["result"]
    if "identity_hash" not in state:
        initial = np.stack([_rng(seed, 4096, i).standard_normal((orientations, hidden_size)) for i in range(n)])
        initial /= np.linalg.norm(initial, axis=-1, keepdims=True)
        initial = initial.astype(np.float32).astype(np.float64)
        state.update(identity_hash=identity_hash, phase=PHASES[0], phase_step=0, chunks=0,
            hidden=np.zeros((n, hidden_size)), tangent=np.repeat(initial[None], len(CHANNELS), axis=0),
            initial_tangent_sha256=hashlib.sha256(initial.tobytes()).hexdigest(), score_chunks=[], input_chunks=[],
            rng_states={phase: [_rng(seed, 8192 + role, i).bit_generator.state for i in range(n)]
                        for role, phase in enumerate(PHASES)})
        job.commit()
    hidden = torch.as_tensor(state["hidden"], dtype=dtype, device=device)
    tangent = torch.as_tensor(state["tangent"], dtype=dtype, device=device)
    lengths = dict(state_washout=cfg["state_washout"], tangent_warmup=cfg["tangent_warmup"], score=cfg["scored_steps"])
    stop = cfg["scored_steps"]
    boundaries = sorted({stop // 2, stop - stop // 4, stop, *range(cfg["block_steps"], stop, cfg["block_steps"])})
    last_progress = time.monotonic()

    def failure(reason, phase, step):
        job.save_npz("numerical_failure.npz", hidden=hidden.cpu().numpy(), tangent=tangent.cpu().numpy())
        state["result"] = dict(contract=CONTRACT, status="numerical_failure", reason=reason,
            phase=phase, attempted_phase_step=step, optimizer_updates=0, settings=cfg,
            retry_policy="terminal_no_automatic_retry")
        job.commit()
        return state["result"]

    with torch.no_grad():
        while state["phase"] != "complete":
            phase, cursor = state["phase"], state["phase_step"]
            if cursor == lengths[phase]:
                index = PHASES.index(phase) + 1
                state["phase"] = PHASES[index] if index < len(PHASES) else "complete"
                state["phase_step"] = 0
                job.commit()
                continue
            count = min(cfg["chunk_steps"], lengths[phase] - cursor)
            if phase == "score":
                count = min(count, next(b for b in boundaries if b > cursor) - cursor)
            generators = []
            for saved in state["rng_states"][phase]:
                generator = np.random.default_rng()
                generator.bit_generator.state = saved
                generators.append(generator)
            inputs = np.stack([g.standard_normal((count, model.input_dim)) for g in generators], axis=1).astype(np.float32)
            input_hash = hashlib.sha256(inputs.tobytes()).hexdigest()
            inputs_t = torch.as_tensor(inputs, dtype=dtype, device=device)
            if phase == "score":
                sums = torch.zeros((len(CHANNELS), n, orientations), dtype=dtype, device=device)
                rates = torch.zeros((n, hidden_size), dtype=dtype, device=device)
                masses = torch.zeros((n, orientations, hidden_size), dtype=dtype, device=device)
                participation = torch.zeros((n, orientations), dtype=dtype, device=device)
                gate_clips = torch.zeros((n, 2), dtype=torch.int64, device=device)
            for offset in range(count):
                hidden_next, gate, terms = step_components(model, hidden, inputs_t[offset], tangent)
                if not bool(torch.isfinite(hidden_next).all()):
                    return failure("nonfinite_hidden_state", phase, cursor + offset)
                if not bool(torch.isfinite(gate).all()) or bool(((gate < 0) | (gate > 1)).any()):
                    return failure("nonfinite_or_out_of_range_gate", phase, cursor + offset)
                if phase != "state_washout":
                    propagated = propagate_channels(terms)
                    norms = torch.linalg.vector_norm(propagated, dim=-1)
                    if not bool(torch.isfinite(norms).all()) or bool((norms <= 0).any()):
                        return failure("nonfinite_or_zero_tangent", phase, cursor + offset)
                    tangent = propagated / norms[..., None]
                    if phase == "score":
                        sums += torch.log(norms)
                        eps = np.finfo(np.float64).eps
                        rates += -torch.log1p(-torch.clamp(gate, min=eps, max=1-eps))
                        gate_clips[:, 0] += (gate <= eps).sum(dim=1)
                        gate_clips[:, 1] += (gate >= 1-eps).sum(dim=1)
                        mass = tangent[0].square()
                        masses += mass
                        participation += 1. / mass.square().sum(dim=-1)
                hidden = hidden_next
                now = time.monotonic()
                if now - last_progress >= 30:
                    print(f"mechanism dtype=float64 phase={phase} steps={cursor+offset+1}/{lengths[phase]}", flush=True)
                    last_progress = now
            if phase == "score":
                name = f"statistics_{cursor:09d}_{cursor+count:09d}.npz"
                job.save_npz(name, start=np.asarray(cursor), stop=np.asarray(cursor+count),
                    lognorm_sums=sums.cpu().numpy(), rate_sums=rates.cpu().numpy(),
                    tangent_mass_sums=masses.cpu().numpy(), participation_sums=participation.cpu().numpy(),
                    gate_clip_counts=gate_clips.cpu().numpy(),
                    canonical_input_sha256=np.asarray(input_hash))
                state["score_chunks"].append(dict(name=name, start=cursor, stop=cursor+count))
            state["input_chunks"].append(dict(phase=phase, start=cursor, stop=cursor+count, sha256=input_hash))
            state["rng_states"][phase] = [g.bit_generator.state for g in generators]
            state["phase_step"] = cursor + count
            state["hidden"] = hidden.cpu().numpy().copy()
            state["tangent"] = tangent.cpu().numpy().copy()
            state["chunks"] += 1
            if state["chunks"] % cfg["checkpoint_chunks"] == 0 or state["phase_step"] == lengths[phase]:
                job.commit()
    result, arrays = summarize_chunks(job.directory, state["score_chunks"], cfg, spectrum_cfg)
    name = "matched_late_spectrum_and_tangent_mass.npz"
    # An interrupted final summary can leave an unreferenced atomic output;
    # AuditJob overwrites only such uncommitted files, never committed artifacts.
    job.save_npz(name, **arrays)
    result.update(matched_arrays_file=name, input_chunks=state["input_chunks"],
                  initial_tangent_sha256=state["initial_tangent_sha256"])
    state["result"] = result
    job.commit()
    return result
