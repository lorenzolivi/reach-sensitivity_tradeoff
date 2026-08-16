"""Shared contracts for Experiment 1's strategy comparison.

Experiment 1 compares two prescriptions on one preregistered operating domain:

* Fisher-only selects the task-feasible point with largest measured Fisher
  information;
* RSB selects the greatest-reach task-feasible point that also satisfies the
  declared Fisher-stability, steerability, and upper-boundary margins.

The confirmatory claim is conjunctive.  RSB must retain non-inferior nominal
task performance, gain more continuous law-space tracking improvement from
enabling the controller, retain non-inferior task performance while tracking
the new command, and retain its own nominal task performance within a fixed
margin.  The authority endpoint is a paired difference-in-differences, so
spontaneous relaxation cannot be credited to a controller that did not act.
Threshold occupancy, passive response, and physical displacement-recovery are
retained as supporting mechanism outcomes.  All comparisons are paired at the
independently trained seed level; repeated disturbance trajectories are
averaged within seed before uncertainty is computed.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import NormalDist
from typing import Iterable, Mapping, Sequence

import numpy as np


EXPERIMENT1_PROTOCOL_VERSION = 9
STRATEGIES = ("fisher", "rsb")
CONTROLLER_MODES = ("on", "off")

EXACT_LAW_ESTIMATOR = "exact_fixed_support_truncated_pareto"
POOLED_LAW_ESTIMATOR = "pooled_window_fixed_support_truncated_pareto"
INSTANTANEOUS_LAW_ESTIMATOR = (
    "instantaneous_checkpoint_fixed_support_truncated_pareto"
)
POOLED_EMPIRICAL_ESTIMATOR = "pooled_window_fixed_bin_empirical_spectrum"


def parse_sequence(value, cast=float) -> list:
    """Parse a profile list or a comma-separated launcher override."""
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, (list, tuple, np.ndarray)):
        items = list(value)
    else:
        items = [value]
    return [cast(item) for item in items]


def strategy_blind_reference_control(values: Sequence[float]) -> dict:
    """Return a deterministic interior log-midpoint outside the candidate set.

    For an even ladder this is the central log-cell midpoint.  For an odd
    ladder it is the midpoint of the central point and its upper neighbour.
    The rule uses only the registered ladder and is therefore independent of
    either strategy's selected operating point or comparative outcomes.
    """
    controls = np.asarray(values, dtype=float)
    if controls.size < 3:
        raise ValueError("the operating ladder must contain at least three controls")
    if np.any(~np.isfinite(controls)) or np.any(controls <= 0.0):
        raise ValueError("reference controls must be finite and positive")
    if np.any(np.diff(controls) <= 0.0):
        raise ValueError("reference controls must be strictly increasing")
    if controls.size % 2 == 0:
        lower_index = controls.size // 2 - 1
    else:
        lower_index = controls.size // 2
    upper_index = lower_index + 1
    reference = float(math.sqrt(controls[lower_index] * controls[upper_index]))
    if np.any(np.isclose(reference, controls, rtol=1e-12, atol=0.0)):
        raise ValueError("the strategy-blind reference coincides with a candidate")
    return {
        "ready": True,
        "status": "ready",
        "reference_control": reference,
        "lower_control_index": int(lower_index),
        "upper_control_index": int(upper_index),
        "lower_control": float(controls[lower_index]),
        "upper_control": float(controls[upper_index]),
        "rule": "interior_log_cell_midpoint",
    }


def law_space_bracketing_reference_control(
    candidates: Sequence[Mapping],
    *,
    target_beta: float,
    tau_min: float,
    tau_max: float,
) -> dict:
    """Choose a noncandidate control midpoint that brackets a fixed law.

    The cell is selected from the pre-outcome operating-law map before either
    strategy selector is applied.  Only adjacent, instrument-valid registered
    controls may bracket the fixed target beta.  Exact symmetric KL breaks any
    tie, so the rule is expressed in the same law chart as the command.
    """
    target = float(target_beta)
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("the law-space reference beta must be positive")
    rows = sorted(candidates, key=lambda row: int(row["control_index"]))
    if len(rows) < 2:
        raise ValueError("the law-space reference needs at least two controls")
    controls = np.asarray([float(row["control_value"]) for row in rows])
    if np.any(~np.isfinite(controls)) or np.any(controls <= 0.0):
        raise ValueError("reference controls must be finite and positive")
    if np.any(np.diff(controls) <= 0.0):
        raise ValueError("reference controls must be strictly increasing")

    brackets = []
    for lower, upper in zip(rows[:-1], rows[1:]):
        if not (
            bool(lower.get("instrument_valid", False))
            and bool(upper.get("instrument_valid", False))
        ):
            continue
        beta_lower = float(lower.get("beta", float("nan")))
        beta_upper = float(upper.get("beta", float("nan")))
        if not np.isfinite(beta_lower) or not np.isfinite(beta_upper):
            continue
        if not min(beta_lower, beta_upper) <= target <= max(
            beta_lower, beta_upper
        ):
            continue
        endpoint_kls = (
            truncated_pareto_symmetric_kl(
                beta_lower, target, float(tau_min), float(tau_max)
            ),
            truncated_pareto_symmetric_kl(
                beta_upper, target, float(tau_min), float(tau_max)
            ),
        )
        brackets.append((
            max(endpoint_kls),
            sum(endpoint_kls),
            int(lower["control_index"]),
            lower,
            upper,
            endpoint_kls,
        ))

    if not brackets:
        return {
            "ready": False,
            "status": "no_instrument_valid_law_space_bracket",
            "reference_control": None,
            "target_beta": target,
            "rule": "measured_law_space_bracketing_log_midpoint",
        }

    _, _, _, lower, upper, endpoint_kls = min(
        brackets, key=lambda item: item[:3]
    )
    lower_control = float(lower["control_value"])
    upper_control = float(upper["control_value"])
    reference = float(math.sqrt(lower_control * upper_control))
    if np.any(np.isclose(reference, controls, rtol=1e-12, atol=0.0)):
        raise ValueError("the law-space reference coincides with a candidate")
    return {
        "ready": True,
        "status": "ready",
        "reference_control": reference,
        "lower_control_index": int(lower["control_index"]),
        "upper_control_index": int(upper["control_index"]),
        "lower_control": lower_control,
        "upper_control": upper_control,
        "lower_beta": float(lower["beta"]),
        "upper_beta": float(upper["beta"]),
        "target_beta": target,
        "lower_endpoint_kl": float(endpoint_kls[0]),
        "upper_endpoint_kl": float(endpoint_kls[1]),
        "rule": "measured_law_space_bracketing_log_midpoint",
        "operating_domain_map_used_before_strategy_selection": True,
    }


def calibrate_reference_schedule(
    candidate_exit_times: Mapping[float, Sequence[float | None]],
    *,
    probe_horizon: int,
    target_exit_fraction: float,
    max_immediate_exit_fraction: float,
    minimum_horizon: int,
) -> dict:
    """Choose disturbance cadence and horizon from strategy-blind reference paths.

    The smallest candidate scale is preferred.  It is admissible only when the
    first registered block is not a floor effect and an order-one fraction of
    reference paths exits by the probe horizon.  The selected horizon is the
    first block attaining the target exit fraction, bounded below by the
    preregistered minimum.
    """
    horizon = int(probe_horizon)
    minimum = int(minimum_horizon)
    target = float(target_exit_fraction)
    immediate_max = float(max_immediate_exit_fraction)
    if horizon < 1 or not 1 <= minimum <= horizon:
        raise ValueError("calibration horizons must satisfy 1 <= minimum <= probe")
    if not 0.0 < target <= 1.0:
        raise ValueError("target_exit_fraction must lie in (0, 1]")
    if not 0.0 <= immediate_max < target:
        raise ValueError(
            "max_immediate_exit_fraction must lie in [0, target_exit_fraction)"
        )
    if not candidate_exit_times:
        raise ValueError("at least one calibration scale is required")

    exits_by_scale: dict[float, list[float | None]] = {}
    for raw_scale, raw_exits in candidate_exit_times.items():
        scale = float(raw_scale)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("calibration scales must be finite and positive")
        if scale in exits_by_scale:
            raise ValueError("calibration scales must be unique after conversion")
        exits_by_scale[scale] = list(raw_exits)

    rows = []
    for scale in sorted(exits_by_scale):
        exits = exits_by_scale[scale]
        if not exits:
            raise ValueError("every calibration scale needs at least one path")
        observed = np.asarray([
            float(value) if value is not None and np.isfinite(value) else np.inf
            for value in exits
        ])
        immediate = float(np.mean(observed <= 1.0))
        final = float(np.mean(observed <= horizon))
        admissible = bool(immediate <= immediate_max and final >= target)
        rows.append({
            "scale": float(scale),
            "n_reference_paths": int(observed.size),
            "immediate_exit_fraction": immediate,
            "probe_horizon_exit_fraction": final,
            "admissible": admissible,
        })

    admissible_rows = [row for row in rows if row["admissible"]]
    if not admissible_rows:
        has_enough_exits = any(
            row["probe_horizon_exit_fraction"] >= target for row in rows
        )
        status = (
            "immediate_exit_floor_at_all_informative_scales"
            if has_enough_exits else "insufficient_reference_exits"
        )
        return {
            "status": status,
            "ready": False,
            "selected_scale": None,
            "selected_horizon": None,
            "reference_exit_fraction": None,
            "candidates": rows,
        }

    selected = admissible_rows[0]
    selected_exits = np.asarray([
        float(value) if value is not None and np.isfinite(value) else np.inf
        for value in exits_by_scale[selected["scale"]]
    ])
    selected_horizon = None
    selected_fraction = None
    for block in range(minimum, horizon + 1):
        fraction = float(np.mean(selected_exits <= block))
        if fraction >= target:
            selected_horizon = int(block)
            selected_fraction = fraction
            break
    if selected_horizon is None:
        raise RuntimeError("admissible calibration scale has no admissible horizon")
    return {
        "status": "ready",
        "ready": True,
        "selected_scale": float(selected["scale"]),
        "selected_horizon": selected_horizon,
        "reference_exit_fraction": selected_fraction,
        "candidates": rows,
    }


def calibrate_step_response_cadence(
    responses_by_settle: Mapping[int, Sequence[float]],
    *,
    expected_response_sign: int,
    minimum_reference_response: float,
    minimum_sign_agreement: float,
    minimum_expected_sign_consistency: float,
    maximum_relative_error: float,
    minimum_valid_fraction: float,
) -> dict:
    """Choose a fixed settle time from strategy-blind paired step responses.

    Every candidate is compared with the longest registered settle time, which
    is the calibration-only reference response.  The two longest candidates
    must first agree with one another and with the externally registered route
    sign.  The smallest candidate is then accepted when it has sufficient
    complete paths, agrees pathwise with the reference, confirms the route sign,
    and reproduces the reference median within the registered relative error.
    The rule sees no strategy selection or comparison outcome.
    """
    if not responses_by_settle:
        raise ValueError("at least one command settle candidate is required")
    if float(minimum_reference_response) <= 0.0:
        raise ValueError("minimum_reference_response must be positive")
    expected_sign = int(expected_response_sign)
    if expected_sign not in {-1, 1}:
        raise ValueError("expected_response_sign must be -1 or +1")
    if not 0.0 < float(minimum_sign_agreement) <= 1.0:
        raise ValueError("minimum_sign_agreement must lie in (0, 1]")
    if not 0.0 < float(minimum_expected_sign_consistency) <= 1.0:
        raise ValueError(
            "minimum_expected_sign_consistency must lie in (0, 1]"
        )
    if float(maximum_relative_error) < 0.0:
        raise ValueError("maximum_relative_error must be nonnegative")
    if not 0.0 < float(minimum_valid_fraction) <= 1.0:
        raise ValueError("minimum_valid_fraction must lie in (0, 1]")

    converted: dict[int, np.ndarray] = {}
    planned = None
    for raw_settle, raw_values in responses_by_settle.items():
        settle = int(raw_settle)
        if settle < 0 or settle != raw_settle:
            raise ValueError("command settle candidates must be nonnegative integers")
        values = np.asarray(list(raw_values), dtype=float)
        if planned is None:
            planned = int(values.size)
        elif int(values.size) != planned:
            raise ValueError("all command cadence candidates need aligned paths")
        converted[settle] = values
    if not planned:
        raise ValueError("command cadence calibration needs at least one path")

    if len(converted) < 2:
        raise ValueError(
            "command cadence calibration needs two distinct long candidates"
        )
    ordered_settles = sorted(converted)
    validation_settle = ordered_settles[-2]
    reference_settle = ordered_settles[-1]
    reference = converted[reference_settle]
    validation = converted[validation_settle]
    reference_finite = reference[np.isfinite(reference)]
    reference_median = (
        float(np.median(reference_finite))
        if reference_finite.size else float("nan")
    )
    reference_valid_fraction = float(reference_finite.size / planned)
    reference_expected_sign_consistency = (
        float(np.mean(expected_sign * reference_finite > 0.0))
        if reference_finite.size else 0.0
    )
    weak_reference = bool(
        not np.isfinite(reference_median)
        or abs(reference_median) < float(minimum_reference_response)
        or reference_valid_fraction < float(minimum_valid_fraction)
    )

    long_joint = np.isfinite(validation) & np.isfinite(reference)
    long_valid_fraction = float(np.mean(long_joint))
    if np.any(long_joint):
        validation_median = float(np.median(validation[long_joint]))
        validation_expected_sign_consistency = float(np.mean(
            expected_sign * validation[long_joint] > 0.0
        ))
        long_sign_agreement = float(np.mean(
            validation[long_joint] * reference[long_joint] > 0.0
        ))
    else:
        validation_median = float("nan")
        validation_expected_sign_consistency = 0.0
        long_sign_agreement = 0.0
    long_relative_error = (
        abs(validation_median - reference_median) / abs(reference_median)
        if np.isfinite(validation_median)
        and np.isfinite(reference_median)
        and abs(reference_median) > 0.0
        else float("inf")
    )
    reference_sign_certified = bool(
        reference_expected_sign_consistency
        >= float(minimum_expected_sign_consistency)
    )
    long_pair_stable = bool(
        not weak_reference
        and reference_sign_certified
        and long_valid_fraction >= float(minimum_valid_fraction)
        and np.isfinite(validation_median)
        and expected_sign * validation_median
        >= float(minimum_reference_response)
        and validation_expected_sign_consistency
        >= float(minimum_expected_sign_consistency)
        and long_sign_agreement >= float(minimum_sign_agreement)
        and long_relative_error <= float(maximum_relative_error)
    )

    rows = []
    for settle in sorted(converted):
        candidate = converted[settle]
        joint = np.isfinite(candidate) & np.isfinite(reference)
        valid_fraction = float(np.mean(joint))
        if np.any(joint):
            candidate_median = float(np.median(candidate[joint]))
            sign_agreement = float(np.mean(
                candidate[joint] * reference[joint] > 0.0
            ))
            expected_sign_consistency = float(np.mean(
                expected_sign * candidate[joint] > 0.0
            ))
        else:
            candidate_median = float("nan")
            sign_agreement = 0.0
            expected_sign_consistency = 0.0
        relative_error = (
            abs(candidate_median - reference_median) / abs(reference_median)
            if np.isfinite(candidate_median)
            and np.isfinite(reference_median)
            and abs(reference_median) > 0.0
            else float("inf")
        )
        admissible = bool(
            long_pair_stable
            and valid_fraction >= float(minimum_valid_fraction)
            and sign_agreement >= float(minimum_sign_agreement)
            and expected_sign * candidate_median
            >= float(minimum_reference_response)
            and expected_sign_consistency
            >= float(minimum_expected_sign_consistency)
            and relative_error <= float(maximum_relative_error)
        )
        rows.append({
            "settle_steps": int(settle),
            "n_planned_paths": int(planned),
            "n_joint_valid_paths": int(np.sum(joint)),
            "valid_fraction": valid_fraction,
            "median_signed_response": candidate_median,
            "reference_settle_steps": int(reference_settle),
            "reference_median_signed_response": reference_median,
            "expected_response_sign": expected_sign,
            "expected_sign_consistency": expected_sign_consistency,
            "sign_agreement": sign_agreement,
            "relative_response_error": relative_error,
            "long_validation_settle_steps": int(validation_settle),
            "long_validation_median_signed_response": validation_median,
            "long_horizon_pair_sign_agreement": long_sign_agreement,
            "long_horizon_pair_relative_error": long_relative_error,
            "long_horizon_pair_stable": long_pair_stable,
            "admissible": admissible,
        })

    if weak_reference:
        return {
            "status": "insufficient_resolved_reference_paths",
            "ready": False,
            "selected_settle_steps": None,
            "reference_settle_steps": int(reference_settle),
            "reference_median_signed_response": (
                reference_median if np.isfinite(reference_median) else None
            ),
            "reference_valid_fraction": reference_valid_fraction,
            "reference_expected_sign_consistency": (
                reference_expected_sign_consistency
            ),
            "expected_response_sign": expected_sign,
            "long_validation_settle_steps": int(validation_settle),
            "long_horizon_pair_stable": False,
            "candidates": rows,
        }
    if not reference_sign_certified:
        return {
            "status": "wrong_sign_reference_command_response",
            "ready": False,
            "selected_settle_steps": None,
            "reference_settle_steps": int(reference_settle),
            "reference_median_signed_response": reference_median,
            "reference_valid_fraction": reference_valid_fraction,
            "reference_expected_sign_consistency": (
                reference_expected_sign_consistency
            ),
            "expected_response_sign": expected_sign,
            "long_validation_settle_steps": int(validation_settle),
            "long_horizon_pair_stable": False,
            "candidates": rows,
        }
    if not long_pair_stable:
        return {
            "status": "unstable_long_horizon_command_response",
            "ready": False,
            "selected_settle_steps": None,
            "reference_settle_steps": int(reference_settle),
            "reference_median_signed_response": reference_median,
            "reference_valid_fraction": reference_valid_fraction,
            "reference_expected_sign_consistency": (
                reference_expected_sign_consistency
            ),
            "expected_response_sign": expected_sign,
            "long_validation_settle_steps": int(validation_settle),
            "long_validation_median_signed_response": validation_median,
            "long_horizon_pair_sign_agreement": long_sign_agreement,
            "long_horizon_pair_relative_error": long_relative_error,
            "long_horizon_pair_stable": False,
            "candidates": rows,
        }
    selected = next((row for row in rows if row["admissible"]), None)
    return {
        "status": "ready" if selected is not None else "no_settled_command_cadence",
        "ready": selected is not None,
        "selected_settle_steps": (
            int(selected["settle_steps"]) if selected is not None else None
        ),
        "reference_settle_steps": int(reference_settle),
        "reference_median_signed_response": reference_median,
        "reference_valid_fraction": reference_valid_fraction,
        "reference_expected_sign_consistency": (
            reference_expected_sign_consistency
        ),
        "expected_response_sign": expected_sign,
        "long_validation_settle_steps": int(validation_settle),
        "long_validation_median_signed_response": validation_median,
        "long_horizon_pair_sign_agreement": long_sign_agreement,
        "long_horizon_pair_relative_error": long_relative_error,
        "long_horizon_pair_stable": long_pair_stable,
        "candidates": rows,
    }


def alternating_command_target(
    operating_beta: float,
    displaced_beta: float,
    block: int,
    dwell_blocks: int,
) -> dict:
    """Return the preregistered two-state command for one trajectory block."""
    block_index = int(block)
    dwell = int(dwell_blocks)
    if block_index < 0:
        raise ValueError("command block must be nonnegative")
    if dwell < 1:
        raise ValueError("command dwell must contain at least one block")
    phase_index = 0 if block_index == 0 else (block_index - 1) // dwell
    displaced_phase = phase_index % 2 == 0
    return {
        "target_beta": float(displaced_beta if displaced_phase else operating_beta),
        "phase": "displaced" if displaced_phase else "return",
        "phase_index": int(phase_index),
        "switch": int(block_index == 1 or (
            block_index > 1 and (block_index - 1) % dwell == 0
        )),
    }


def alternating_command_horizon(dwell_blocks: int, cycles: int) -> int:
    """Return a horizon containing an integer number of full command cycles."""
    dwell = int(dwell_blocks)
    cycle_count = int(cycles)
    if dwell < 1 or cycle_count < 1:
        raise ValueError("command dwell and cycle count must be positive")
    return 2 * dwell * cycle_count


def command_phase_schedule(
    *,
    settle_steps: int,
    measurement_steps: int,
    settle_multiple: float,
    reference_log_displacement: float | None,
    maximum_log_action: float,
    energy_budget: float,
    cycles: int,
    cadence_ready: bool,
) -> dict:
    """Size a complete-cycle command schedule at the blind reference.

    A phase must be long enough for three independently declared constraints:
    the accepted response settling time, the per-action slew limit, and the
    total squared-action budget over all outward and return legs.  The energy
    bound follows from Cauchy--Schwarz: traversing log-distance ``D`` in ``d``
    actions costs at least ``D**2 / d``.
    """
    settle = int(settle_steps)
    measurement = int(measurement_steps)
    multiplier = float(settle_multiple)
    max_action = float(maximum_log_action)
    budget = float(energy_budget)
    cycle_count = int(cycles)
    if settle < 0 or measurement < 1:
        raise ValueError(
            "command settle/measurement steps must be nonnegative/positive"
        )
    if multiplier < 1.0:
        raise ValueError("command settle multiple must be at least one")
    if max_action <= 0.0 or budget <= 0.0:
        raise ValueError("command action and energy limits must be positive")
    if cycle_count < 1:
        raise ValueError("command cycles must be positive")

    block_steps = settle + measurement
    settle_dwell = max(1, int(math.ceil(
        multiplier * settle / max(block_steps, 1)
    )))
    base = {
        "cadence_ready": bool(cadence_ready),
        "settle_steps": settle,
        "measurement_steps": measurement,
        "block_steps": block_steps,
        "dwell_settle_multiple": multiplier,
        "settling_required_dwell_blocks": settle_dwell,
        "maximum_log_action": max_action,
        "energy_budget": budget,
        "alternation_cycles": cycle_count,
    }
    if not cadence_ready:
        horizon = alternating_command_horizon(settle_dwell, cycle_count)
        return {
            **base,
            "ready": False,
            "status": "rejected_cadence_not_executed",
            "reference_log_displacement": reference_log_displacement,
            "slew_required_dwell_blocks": None,
            "energy_required_dwell_blocks": None,
            "dwell_blocks": settle_dwell,
            "horizon_blocks": horizon,
            "phase_period_blocks": 2 * settle_dwell,
            "switches": 2 * cycle_count,
            "reference_slew_capacity": None,
            "reference_minimum_cycle_energy": None,
            "reference_slew_feasible": False,
            "reference_energy_feasible": False,
        }

    displacement = (
        float(reference_log_displacement)
        if reference_log_displacement is not None else float("nan")
    )
    if not np.isfinite(displacement) or displacement <= 0.0:
        horizon = alternating_command_horizon(settle_dwell, cycle_count)
        return {
            **base,
            "ready": False,
            "status": "rejected_reference_phase_geometry_unresolved",
            "reference_log_displacement": None,
            "slew_required_dwell_blocks": None,
            "energy_required_dwell_blocks": None,
            "dwell_blocks": settle_dwell,
            "horizon_blocks": horizon,
            "phase_period_blocks": 2 * settle_dwell,
            "switches": 2 * cycle_count,
            "reference_slew_capacity": None,
            "reference_minimum_cycle_energy": None,
            "reference_slew_feasible": False,
            "reference_energy_feasible": False,
        }

    slew_dwell = max(1, int(math.ceil(displacement / max_action)))
    energy_dwell = max(1, int(math.ceil(
        2.0 * cycle_count * displacement**2 / budget
    )))
    dwell = max(settle_dwell, slew_dwell, energy_dwell)
    minimum_cycle_energy = 2.0 * cycle_count * displacement**2 / dwell
    slew_capacity = dwell * max_action
    horizon = alternating_command_horizon(dwell, cycle_count)
    slew_feasible = bool(slew_capacity + 1.0e-12 >= displacement)
    energy_feasible = bool(minimum_cycle_energy <= budget + 1.0e-12)
    return {
        **base,
        "ready": bool(slew_feasible and energy_feasible),
        "status": (
            "executable" if slew_feasible and energy_feasible
            else "rejected_reference_phase_infeasible"
        ),
        "reference_log_displacement": displacement,
        "slew_required_dwell_blocks": slew_dwell,
        "energy_required_dwell_blocks": energy_dwell,
        "dwell_blocks": dwell,
        "horizon_blocks": horizon,
        "phase_period_blocks": 2 * dwell,
        "switches": 2 * cycle_count,
        "reference_slew_capacity": slew_capacity,
        "reference_minimum_cycle_energy": minimum_cycle_energy,
        "reference_slew_feasible": slew_feasible,
        "reference_energy_feasible": energy_feasible,
    }


def linearized_actuator_reachability(
    *,
    operating_eta: float,
    operating_beta: float,
    displaced_beta: float,
    signed_log_gain: float,
    actuator_eta_min: float,
    actuator_eta_max: float,
    log_margin: float,
    expected_gain_sign: int,
) -> dict:
    """Certify that both alternating-law endpoints lie inside actuator bounds.

    The displaced endpoint is mapped into the declared actuator chart with the
    same registered local route derivative used by the feedback controller.
    This is a pre-command geometry check, not an observed trajectory outcome.
    """
    eta = float(operating_eta)
    beta = float(operating_beta)
    target = float(displaced_beta)
    gain = float(signed_log_gain)
    eta_min = float(actuator_eta_min)
    eta_max = float(actuator_eta_max)
    margin = float(log_margin)
    expected_sign = int(expected_gain_sign)
    if eta <= 0.0 or eta_min <= 0.0 or eta_max <= eta_min:
        raise ValueError("actuator eta bounds must satisfy 0 < min < max")
    if margin < 0.0:
        raise ValueError("actuator log margin must be nonnegative")
    if expected_sign not in {-1, 1}:
        raise ValueError("expected_gain_sign must be -1 or +1")

    reasons = []
    if not np.isfinite(beta) or not np.isfinite(target):
        reasons.append("command_beta_nonfinite")
    if not np.isfinite(gain) or abs(gain) <= 1.0e-12:
        reasons.append("registered_route_gain_unresolved")
    elif int(np.sign(gain)) != expected_sign:
        reasons.append("registered_route_gain_sign_mismatch")

    predicted_log_eta = float("nan")
    predicted_eta = float("nan")
    if not reasons:
        predicted_log_eta = math.log(eta) + (target - beta) / gain
        predicted_eta = math.exp(predicted_log_eta)
        interior_lo = math.log(eta_min) + margin
        interior_hi = math.log(eta_max) - margin
        for label, value in (
            ("operating", math.log(eta)),
            ("displaced", predicted_log_eta),
        ):
            if value < interior_lo or value > interior_hi:
                reasons.append(f"{label}_eta_lacks_registered_margin")

    return {
        "reachable": not reasons,
        "predicted_displaced_eta": predicted_eta,
        "predicted_log_eta_change": (
            predicted_log_eta - math.log(eta)
            if np.isfinite(predicted_log_eta) else float("nan")
        ),
        "actuator_eta_min": eta_min,
        "actuator_eta_max": eta_max,
        "actuator_log_margin": margin,
        "expected_gain_sign": expected_sign,
        "failure_reasons": ";".join(reasons),
    }


def normalized_pareto_symmetric_kl(beta_a: float, beta_b: float) -> float:
    """Exact symmetric KL between normalized Pareto laws.

    In ``y=log(tau/tau_min)``, the normalized Pareto family is exponential
    with rate ``beta``.  The returned convention is the average of the two KL
    directions, matching :func:`rstlib.core.measurement.symmetric_kl_spectra`.
    """
    a = float(beta_a)
    b = float(beta_b)
    if a <= 0.0 or b <= 0.0:
        raise ValueError("beta values must be positive")
    return 0.5 * (b / a + a / b - 2.0)


def truncated_pareto_symmetric_kl(
    beta_a: float,
    beta_b: float,
    tau_min: float,
    tau_max: float,
) -> float:
    """Exact symmetric KL between fixed-support truncated Pareto laws."""
    a = float(beta_a)
    b = float(beta_b)
    lower = float(tau_min)
    upper = float(tau_max)
    if a <= 0.0 or b <= 0.0:
        raise ValueError("beta values must be positive")
    if lower <= 0.0 or upper <= lower:
        raise ValueError("tau support must satisfy 0 < tau_min < tau_max")
    width = float(np.log(upper / lower))

    def mean_log_offset(beta: float) -> float:
        x = beta * width
        if abs(x) < 1.0e-4:
            return width * (
                0.5 - x / 12.0 + x**3 / 720.0 - x**5 / 30_240.0
            )
        return 1.0 / beta - width / float(np.expm1(x))

    value = 0.5 * (b - a) * (mean_log_offset(a) - mean_log_offset(b))
    return float(max(0.0, value))


def assert_matching_estimator_class(
    estimator_a: str, estimator_b: str, *, context: str
) -> None:
    """Reject KL comparisons between statistically different law estimators."""
    left = str(estimator_a).strip()
    right = str(estimator_b).strip()
    if not left or not right:
        raise ValueError(f"{context}: KL estimator classes must be declared")
    if left != right:
        raise ValueError(
            f"{context}: KL estimator-class mismatch ({left!r} versus {right!r})"
        )


def matched_truncated_pareto_symmetric_kl(
    beta_a: float,
    beta_b: float,
    tau_min: float,
    tau_max: float,
    *,
    estimator_a: str,
    estimator_b: str,
    context: str,
) -> float:
    """Compute fitted-law KL only after enforcing estimator-class identity."""
    assert_matching_estimator_class(
        estimator_a, estimator_b, context=context
    )
    return truncated_pareto_symmetric_kl(beta_a, beta_b, tau_min, tau_max)


def equal_kl_beta_target(
    beta: float,
    target_kl: float,
    tau_min: float,
    tau_max: float,
    *,
    upper_beta: float,
    iterations: int = 80,
) -> float:
    """Move toward larger beta by a registered symmetric-KL distance.

    The increasing-beta direction is common to both prescriptions and points
    away from the broadening edge.  Matching the displacement in law space,
    rather than in beta or control coordinates, gives both strategies the same
    distributional recovery demand.
    """
    origin = float(beta)
    distance = float(target_kl)
    upper = float(upper_beta)
    if not 0.0 < origin < upper:
        raise ValueError("beta must lie strictly below upper_beta")
    if not np.isfinite(distance) or distance <= 0.0:
        raise ValueError("target_kl must be finite and positive")
    attainable = matched_truncated_pareto_symmetric_kl(
        origin,
        upper,
        tau_min,
        tau_max,
        estimator_a=EXACT_LAW_ESTIMATOR,
        estimator_b=EXACT_LAW_ESTIMATOR,
        context="equal-KL command attainability",
    )
    if attainable < distance:
        raise ValueError("equal-KL displacement is not attainable below upper_beta")
    lo = origin
    hi = upper
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        value = matched_truncated_pareto_symmetric_kl(
            origin,
            mid,
            tau_min,
            tau_max,
            estimator_a=EXACT_LAW_ESTIMATOR,
            estimator_b=EXACT_LAW_ESTIMATOR,
            context="equal-KL command bisection",
        )
        if value < distance:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def truncated_pareto_law_midpoint(
    lower_beta: float,
    upper_beta: float,
    tau_min: float,
    tau_max: float,
    *,
    iterations: int = 80,
) -> float:
    """Return the symmetric-KL midpoint of a registered beta interval."""
    lower = float(lower_beta)
    upper = float(upper_beta)
    if not 0.0 < lower < upper:
        raise ValueError("beta bounds must satisfy 0 < lower_beta < upper_beta")
    lo = lower
    hi = upper
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        lower_distance = truncated_pareto_symmetric_kl(
            lower, mid, tau_min, tau_max
        )
        upper_distance = truncated_pareto_symmetric_kl(
            mid, upper, tau_min, tau_max
        )
        if lower_distance < upper_distance:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def _equal_kl_target_on_segment(
    origin: float,
    endpoint: float,
    target_kl: float,
    tau_min: float,
    tau_max: float,
    *,
    iterations: int,
) -> float | None:
    """Find an exact equal-KL target between two beta values, if attainable."""
    if endpoint == origin:
        return None
    attainable = truncated_pareto_symmetric_kl(
        origin, endpoint, tau_min, tau_max
    )
    tolerance = 1.0e-12 * max(1.0, abs(target_kl))
    if attainable + tolerance < target_kl:
        return None
    lo = 0.0
    hi = 1.0
    for _ in range(int(iterations)):
        fraction = 0.5 * (lo + hi)
        candidate = origin + fraction * (endpoint - origin)
        distance = truncated_pareto_symmetric_kl(
            origin, candidate, tau_min, tau_max
        )
        if distance < target_kl:
            lo = fraction
        else:
            hi = fraction
    return float(origin + 0.5 * (lo + hi) * (endpoint - origin))


def interior_seeking_equal_kl_beta_target(
    beta: float,
    target_kl: float,
    tau_min: float,
    tau_max: float,
    *,
    lower_beta: float,
    upper_beta: float,
    iterations: int = 80,
) -> dict:
    """Choose an exact equal-KL command by a fixed interior-seeking rule.

    The reference law is the symmetric-KL midpoint of the registered beta
    interval.  For an origin inside that interval, all exact-dose candidates
    toward either boundary are constructed and the candidate closest in KL to
    the fixed midpoint is selected.  If the origin lies outside the interval,
    the command points toward the midpoint.  Remaining ties select the smaller
    beta.  The rule uses no task or trajectory outcome.
    """
    origin = float(beta)
    distance = float(target_kl)
    lower = float(lower_beta)
    upper = float(upper_beta)
    if not np.isfinite(origin) or origin <= 0.0:
        raise ValueError("beta must be finite and positive")
    if not np.isfinite(distance) or distance <= 0.0:
        raise ValueError("target_kl must be finite and positive")
    center = truncated_pareto_law_midpoint(
        lower, upper, tau_min, tau_max, iterations=iterations
    )

    if origin < lower:
        endpoints = (center,)
        location = "below_registered_interval"
    elif origin > upper:
        endpoints = (center,)
        location = "above_registered_interval"
    else:
        endpoints = (lower, upper)
        location = "inside_registered_interval"

    candidates = []
    for endpoint in endpoints:
        target = _equal_kl_target_on_segment(
            origin,
            endpoint,
            distance,
            tau_min,
            tau_max,
            iterations=iterations,
        )
        if target is None:
            continue
        candidates.append({
            "beta": float(target),
            "direction": (
                "increasing_beta" if target > origin else "decreasing_beta"
            ),
            "center_distance_kl": truncated_pareto_symmetric_kl(
                target, center, tau_min, tau_max
            ),
        })
    if not candidates:
        raise ValueError(
            "equal-KL command is unattainable under the registered "
            "interior-seeking geometry"
        )
    selected = min(
        candidates,
        key=lambda row: (float(row["center_distance_kl"]), float(row["beta"])),
    )
    return {
        "target_beta": float(selected["beta"]),
        "direction": str(selected["direction"]),
        "center_beta": float(center),
        "origin_location": location,
        "candidate_count": len(candidates),
        "candidate_betas": [float(row["beta"]) for row in candidates],
        "selection_rule": "closest_to_fixed_kl_midpoint_then_smaller_beta",
    }


def select_strategies(candidates: Sequence[Mapping], config: Mapping) -> dict:
    """Select Fisher-only and RSB prescriptions from the same feasible set.

    Candidate rows must contain ``control_index``, ``beta``, ``reach``,
    ``fisher_information``, ``task_score_selection``, ``steerability_lcb``,
    and ``instrument_valid``.  The task threshold is applied before either
    strategy is allowed to select.  A smoke profile may request a diagnostic
    RSB fallback; that choice is visibly uncertified and can never support the
    confirmatory verdict.
    """
    task_min = float(config["task_min_score"])
    fisher_cap = float(config["fisher_information_cap"])
    steer_floor = float(config["steerability_floor"])
    upper_margin = float(config["upper_beta_margin"])
    allow_fallback = bool(config.get("allow_diagnostic_selection", False))

    annotated: list[dict] = []
    for raw in candidates:
        row = dict(raw)
        beta = float(row.get("beta", float("nan")))
        task = float(row.get("task_score_selection", float("nan")))
        common_reasons: list[str] = []
        if not bool(row.get("instrument_valid", False)):
            common_reasons.append("instrument_invalid")
        if not np.isfinite(beta) or not 0.0 < beta < 1.0:
            common_reasons.append("beta_outside_rsb_side")
        if not np.isfinite(task) or task < task_min:
            common_reasons.append("task_requirement_not_met")
        row["common_feasible"] = not common_reasons
        row["common_exclusion_reasons"] = ";".join(common_reasons)

        rsb_reasons = list(common_reasons)
        fisher = float(row.get("fisher_information", float("nan")))
        gain_lcb = float(row.get("steerability_lcb", float("nan")))
        if not np.isfinite(fisher) or fisher > fisher_cap:
            rsb_reasons.append("fisher_cap_failed")
        if not np.isfinite(gain_lcb) or gain_lcb < steer_floor:
            rsb_reasons.append("steerability_floor_failed")
        if not np.isfinite(beta) or beta > 1.0 - upper_margin:
            rsb_reasons.append("upper_boundary_margin_failed")
        row["rsb_feasible"] = not rsb_reasons
        row["rsb_exclusion_reasons"] = ";".join(rsb_reasons)
        annotated.append(row)

    common = [row for row in annotated if row["common_feasible"]]
    if not common:
        return {
            "status": "no_common_task_feasible_operating_point",
            "selection_certified": False,
            "fisher": None,
            "rsb": None,
            "candidates": annotated,
        }

    # The stable index tie-break makes the finite-system comparator completely
    # deterministic when estimates happen to coincide.
    fisher_choice = max(
        common,
        key=lambda row: (
            float(row["fisher_information"]),
            -float(row["beta"]),
            -int(row["control_index"]),
        ),
    )
    rsb_pool = [row for row in annotated if row["rsb_feasible"]]
    certified = bool(rsb_pool)
    if not rsb_pool and allow_fallback:
        # Diagnostic fallback keeps smoke runs executable without pretending a
        # failed margin is an RSB-certified operating point.
        rsb_pool = [
            row for row in common
            if np.isfinite(float(row.get("fisher_information", float("nan"))))
            and float(row["fisher_information"]) <= fisher_cap
            and float(row["beta"]) <= 1.0 - upper_margin
        ]
    if not rsb_pool:
        return {
            "status": "no_rsb_feasible_operating_point",
            "selection_certified": False,
            "fisher": fisher_choice,
            "rsb": None,
            "candidates": annotated,
        }

    rsb_choice = max(
        rsb_pool,
        key=lambda row: (
            float(row["reach"]),
            float(row.get("fisher_stability", 0.0)),
            -int(row["control_index"]),
        ),
    )
    return {
        "status": "ready" if certified else "diagnostic_rsb_fallback",
        "selection_certified": certified,
        "fisher": fisher_choice,
        "rsb": rsb_choice,
        "candidates": annotated,
    }


def first_exit_time(values: Sequence[float], threshold: float) -> float | None:
    """First sampled time whose value exceeds ``threshold``; ``None`` if censored."""
    for index, value in enumerate(values):
        if np.isfinite(value) and float(value) > float(threshold):
            return float(index)
    return None


def first_reentry_time(
    values: Sequence[float], threshold: float, *, sustain: int = 1
) -> float | None:
    """First index entering and sustaining a fixed law-space tolerance."""
    xs = np.asarray(values, dtype=float)
    width = int(sustain)
    if width < 1:
        raise ValueError("sustain must be positive")
    for start in range(0, max(0, xs.size - width + 1)):
        window = xs[start:start + width]
        if (
            window.size == width
            and np.all(np.isfinite(window))
            and np.all(window <= float(threshold))
        ):
            return float(start)
    return None


def restricted_mean_time(first_exit: float | None, horizon: float) -> float:
    """Observed time in-region, with right-censoring at the fixed horizon."""
    if first_exit is None or not np.isfinite(first_exit):
        return float(horizon)
    return float(min(max(0.0, first_exit), horizon))


def restricted_region_time(
    values: Sequence[float], threshold: float
) -> float:
    """Trapezoidal time spent in a region over the observed fixed horizon.

    Unlike survival time, this remains meaningful when a command step starts
    outside the target region and a trajectory may enter, leave, and re-enter.
    """
    xs = np.asarray(values, dtype=float)
    if xs.size < 2:
        return 0.0
    inside = (np.isfinite(xs) & (xs <= float(threshold))).astype(float)
    return float(np.sum(0.5 * (inside[1:] + inside[:-1])))


def normalized_auc(values: Sequence[float], times: Sequence[float] | None = None) -> float:
    """Time-normalized trapezoidal AUC on a preregistered horizon."""
    y = np.asarray(values, dtype=float)
    if times is None:
        x = np.arange(y.size, dtype=float)
    else:
        x = np.asarray(times, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(valid)) < 2:
        return float("nan")
    x = x[valid]
    y = y[valid]
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    duration = float(x[-1] - x[0])
    if duration <= 0.0:
        return float("nan")
    area = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
    return area / duration


def sustained_recovery_time(
    values: Sequence[float],
    *,
    nominal: float,
    recovery_fraction: float,
    search_start: int,
    sustain: int,
) -> float | None:
    """First post-disturbance time with sustained recovery; otherwise censored."""
    scores = np.asarray(values, dtype=float)
    if sustain <= 0:
        raise ValueError("sustain must be positive")
    threshold = float(recovery_fraction) * float(nominal)
    for start in range(max(0, int(search_start)), max(0, scores.size - sustain + 1)):
        window = scores[start:start + sustain]
        if window.size == sustain and np.all(np.isfinite(window)) and np.all(window >= threshold):
            return float(start)
    return None


def _bootstrap_mean_bounds(
    values: Sequence[float], confidence: float, bootstrap: int, seed: int
) -> tuple[tuple[float, float], float] | None:
    xs = np.asarray(values, dtype=float)
    xs = xs[np.isfinite(xs)]
    if xs.size < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = np.empty(int(bootstrap), dtype=float)
    for index in range(draws.size):
        draws[index] = float(np.mean(rng.choice(xs, size=xs.size, replace=True)))
    alpha = 1.0 - float(confidence)
    return (
        (
            float(np.quantile(draws, alpha / 2.0)),
            float(np.quantile(draws, 1.0 - alpha / 2.0)),
        ),
        float(np.quantile(draws, alpha)),
    )


def paired_seed_differences(
    trials: Iterable[Mapping], *, condition: str
) -> list[dict]:
    """Pair controller-on recovery paths for the canonical mechanism arm."""
    grouped: dict[tuple[int, str, int], list[Mapping]] = defaultdict(list)
    for row in trials:
        if str(row.get("condition")) != str(condition):
            continue
        if str(row.get("controller_mode", "on")) != "on":
            continue
        strategy = str(row.get("strategy"))
        if strategy not in STRATEGIES:
            continue
        grouped[
            (int(row["seed"]), strategy, int(row.get("trajectory", 0)))
        ].append(row)

    paired: list[dict] = []
    seeds = sorted({key[0] for key in grouped})
    for seed in seeds:
        fisher_trajectories = {
            key[2] for key in grouped if key[0] == seed and key[1] == "fisher"
        }
        rsb_trajectories = {
            key[2] for key in grouped if key[0] == seed and key[1] == "rsb"
        }
        matched = sorted(fisher_trajectories & rsb_trajectories)
        if not matched:
            continue

        def path_average(strategy: str, trajectory: int, key: str) -> float:
            values = np.asarray([
                float(row[key])
                for row in grouped[(seed, strategy, trajectory)]
            ], dtype=float)
            values = values[np.isfinite(values)]
            return float(np.mean(values)) if values.size else float("nan")

        def paired_path_mean(key: str, *, fisher_minus_rsb: bool = False):
            differences = []
            for trajectory in matched:
                fisher = path_average("fisher", trajectory, key)
                rsb = path_average("rsb", trajectory, key)
                if np.isfinite(fisher) and np.isfinite(rsb):
                    differences.append(
                        fisher - rsb if fisher_minus_rsb else rsb - fisher
                    )
            return (
                float(np.mean(differences)) if differences else float("nan"),
                len(differences),
            )

        nominal, nominal_count = paired_path_mean("nominal_task_score")
        recovery, recovery_count = paired_path_mean(
            "restricted_recovery_time", fisher_minus_rsb=True
        )
        disturbed_task, task_count = paired_path_mean("robust_task_auc")
        paired.append({
            "seed": seed,
            "condition": str(condition),
            "fisher_trajectory_count": len(fisher_trajectories),
            "rsb_trajectory_count": len(rsb_trajectories),
            "matched_trajectory_count": len(matched),
            "nominal_task_matched_count": nominal_count,
            "active_recovery_matched_count": recovery_count,
            "disturbed_task_matched_count": task_count,
            "nominal_task_difference": nominal,
            "active_recovery_advantage": recovery,
            "disturbed_task_difference": disturbed_task,
        })
    return paired


def paired_nominal_task_differences(rows: Iterable[Mapping]) -> list[dict]:
    """Pair nominal task scores independently of command-path availability."""
    grouped: dict[tuple[int, str], list[float]] = defaultdict(list)
    for row in rows:
        strategy = str(row.get("strategy"))
        if strategy not in STRATEGIES:
            continue
        value = row.get("nominal_task_score", None)
        if value in {"", None}:
            continue
        score = float(value)
        if np.isfinite(score):
            grouped[(int(row["seed"]), strategy)].append(score)

    paired = []
    for seed in sorted({key[0] for key in grouped}):
        fisher = grouped.get((seed, "fisher"), [])
        rsb = grouped.get((seed, "rsb"), [])
        if not fisher or not rsb:
            continue
        fisher_mean = float(np.mean(fisher))
        rsb_mean = float(np.mean(rsb))
        paired.append({
            "seed": int(seed),
            "fisher_nominal_task_score": fisher_mean,
            "rsb_nominal_task_score": rsb_mean,
            "nominal_task_difference": rsb_mean - fisher_mean,
        })
    return paired


def paired_command_differences(
    trials: Iterable[Mapping], *, condition: str
) -> list[dict]:
    """Form the paired controller-benefit difference-in-differences.

    The primary benefit is the reduction in time-normalized symmetric-KL
    tracking loss when feedback is enabled.  Threshold occupancy is retained as
    a supporting contrast.  Every quantity is paired on controller mode within
    strategy before the RSB-minus-Fisher strategy contrast is formed.
    """
    grouped: dict[tuple[int, str, str, int], list[Mapping]] = defaultdict(list)
    for row in trials:
        if str(row.get("condition")) != str(condition):
            continue
        strategy = str(row.get("strategy"))
        mode = str(row.get("controller_mode", ""))
        if strategy not in STRATEGIES or mode not in CONTROLLER_MODES:
            continue
        grouped[
            (int(row["seed"]), strategy, mode, int(row.get("trajectory", 0)))
        ].append(row)

    paired: list[dict] = []
    seeds = sorted({key[0] for key in grouped})
    for seed in seeds:
        trajectory_sets = {
            (strategy, mode): {
                key[3]
                for key in grouped
                if key[0] == seed and key[1] == strategy and key[2] == mode
            }
            for strategy in STRATEGIES
            for mode in CONTROLLER_MODES
        }
        matched = sorted(set.intersection(*trajectory_sets.values()))
        if not matched:
            continue

        def path_average(
            strategy: str, mode: str, trajectory: int, key: str
        ) -> float:
            values = np.asarray([
                float(row[key])
                for row in grouped[(seed, strategy, mode, trajectory)]
                if key in row and row[key] not in {"", None}
            ], dtype=float)
            values = values[np.isfinite(values)]
            return float(np.mean(values)) if values.size else float("nan")

        path_rows = []
        for trajectory in matched:
            fisher_loss_on = path_average(
                "fisher", "on", trajectory, "command_tracking_kl_auc"
            )
            fisher_loss_off = path_average(
                "fisher", "off", trajectory, "command_tracking_kl_auc"
            )
            rsb_loss_on = path_average(
                "rsb", "on", trajectory, "command_tracking_kl_auc"
            )
            rsb_loss_off = path_average(
                "rsb", "off", trajectory, "command_tracking_kl_auc"
            )
            fisher_tracking_benefit = fisher_loss_off - fisher_loss_on
            rsb_tracking_benefit = rsb_loss_off - rsb_loss_on
            fisher_occupancy_on = path_average(
                "fisher", "on", trajectory, "restricted_command_region_time"
            )
            fisher_occupancy_off = path_average(
                "fisher", "off", trajectory, "restricted_command_region_time"
            )
            rsb_occupancy_on = path_average(
                "rsb", "on", trajectory, "restricted_command_region_time"
            )
            rsb_occupancy_off = path_average(
                "rsb", "off", trajectory, "restricted_command_region_time"
            )
            fisher_occupancy_benefit = (
                fisher_occupancy_on - fisher_occupancy_off
            )
            rsb_occupancy_benefit = rsb_occupancy_on - rsb_occupancy_off
            fisher_nominal = path_average(
                "fisher", "on", trajectory, "nominal_task_score"
            )
            rsb_nominal = path_average(
                "rsb", "on", trajectory, "nominal_task_score"
            )
            fisher_task_on = path_average(
                "fisher", "on", trajectory, "robust_task_auc"
            )
            rsb_task_on = path_average(
                "rsb", "on", trajectory, "robust_task_auc"
            )
            fisher_retention = fisher_task_on - fisher_nominal
            rsb_retention = rsb_task_on - rsb_nominal
            path_rows.append({
                "nominal_task_difference": rsb_nominal - fisher_nominal,
                "fisher_tracking_loss_on": fisher_loss_on,
                "fisher_tracking_loss_off": fisher_loss_off,
                "rsb_tracking_loss_on": rsb_loss_on,
                "rsb_tracking_loss_off": rsb_loss_off,
                "fisher_tracking_benefit": fisher_tracking_benefit,
                "rsb_tracking_benefit": rsb_tracking_benefit,
                "active_tracking_advantage": (
                    rsb_tracking_benefit - fisher_tracking_benefit
                ),
                "fisher_occupancy_benefit": fisher_occupancy_benefit,
                "rsb_occupancy_benefit": rsb_occupancy_benefit,
                "command_occupancy_advantage": (
                    rsb_occupancy_benefit - fisher_occupancy_benefit
                ),
                "disturbed_task_difference": rsb_task_on - fisher_task_on,
                "fisher_task_retention": fisher_retention,
                "rsb_task_retention": rsb_retention,
                "task_retention_difference": rsb_retention - fisher_retention,
                "fisher_off_control_energy": path_average(
                    "fisher", "off", trajectory, "control_energy"
                ),
                "rsb_off_control_energy": path_average(
                    "rsb", "off", trajectory, "control_energy"
                ),
            })

        def mean_key(key: str) -> float:
            values = np.asarray([row[key] for row in path_rows], dtype=float)
            values = values[np.isfinite(values)]
            return float(np.mean(values)) if values.size else float("nan")

        paired.append({
            "seed": int(seed),
            "condition": str(condition),
            "matched_trajectory_count": len(matched),
            **{key: mean_key(key) for key in path_rows[0]},
        })
    return paired


def evaluation_reliability_gate(
    baselines: Iterable[Mapping],
    command_pairs: Sequence[Mapping],
    *,
    planned_seed_pairs: int,
    minimum_fraction: float,
) -> dict:
    """Evaluate placement and command coverage on the planned seed denominator.

    This is an operational gate, not a complete-case filter.  Missing baseline,
    placement, geometry, actuator reachability, or command-endpoint rows remain
    failures in the fixed denominator and therefore cannot disappear from the
    confirmatory verdict.
    """
    planned = int(planned_seed_pairs)
    floor = float(minimum_fraction)
    if planned < 1:
        raise ValueError("planned_seed_pairs must be positive")
    if not 0.0 < floor <= 1.0:
        raise ValueError("minimum_fraction must lie in (0, 1]")

    lookup: dict[tuple[int, str], Mapping] = {}
    for row in baselines:
        strategy = str(row.get("strategy"))
        if strategy in STRATEGIES:
            lookup[(int(row["seed"]), strategy)] = row
    seeds = sorted({key[0] for key in lookup})

    def row_flag(seed: int, strategy: str, key: str) -> bool:
        row = lookup.get((seed, strategy))
        return bool(row is not None and int(row.get(key, 0)))

    observed_nominal_pairs = sum(
        bool(
            lookup.get((seed, "fisher")) is not None
            and lookup.get((seed, "rsb")) is not None
            and np.isfinite(float(lookup[(seed, "fisher")].get(
                "nominal_task_score", float("nan")
            )))
            and np.isfinite(float(lookup[(seed, "rsb")].get(
                "nominal_task_score", float("nan")
            )))
        )
        for seed in seeds
    )
    counts = {
        "paired_nominal_task": int(observed_nominal_pairs),
        "fisher_technical": sum(
            row_flag(seed, "fisher", "technical_eligible") for seed in seeds
        ),
        "rsb_technical": sum(
            row_flag(seed, "rsb", "technical_eligible") for seed in seeds
        ),
        "joint_technical": sum(
            row_flag(seed, "fisher", "technical_eligible")
            and row_flag(seed, "rsb", "technical_eligible")
            for seed in seeds
        ),
        "fisher_placement": sum(
            row_flag(seed, "fisher", "placement_certified") for seed in seeds
        ),
        "rsb_placement": sum(
            row_flag(seed, "rsb", "placement_certified") for seed in seeds
        ),
        "joint_placement": sum(
            row_flag(seed, "fisher", "placement_certified")
            and row_flag(seed, "rsb", "placement_certified")
            for seed in seeds
        ),
        "fisher_command_geometry": sum(
            row_flag(seed, "fisher", "command_geometry_feasible")
            for seed in seeds
        ),
        "rsb_command_geometry": sum(
            row_flag(seed, "rsb", "command_geometry_feasible")
            for seed in seeds
        ),
        "joint_command_geometry": sum(
            row_flag(seed, "fisher", "command_geometry_feasible")
            and row_flag(seed, "rsb", "command_geometry_feasible")
            for seed in seeds
        ),
        "fisher_actuator_reachability": sum(
            row_flag(seed, "fisher", "command_actuator_reachable")
            for seed in seeds
        ),
        "rsb_actuator_reachability": sum(
            row_flag(seed, "rsb", "command_actuator_reachable")
            for seed in seeds
        ),
        "joint_actuator_reachability": sum(
            row_flag(seed, "fisher", "command_actuator_reachable")
            and row_flag(seed, "rsb", "command_actuator_reachable")
            for seed in seeds
        ),
        "observed_command_endpoint": len({
            int(row["seed"])
            for row in command_pairs
            if np.isfinite(float(row.get(
                "active_tracking_advantage", float("nan")
            )))
            and np.isfinite(float(row.get(
                "disturbed_task_difference", float("nan")
            )))
            and np.isfinite(float(row.get(
                "rsb_task_retention", float("nan")
            )))
        }),
    }
    fractions = {
        key: float(value / planned) for key, value in counts.items()
    }
    passed_by_criterion = {
        key: bool(value >= floor) for key, value in fractions.items()
    }
    failed = [key for key, passed in passed_by_criterion.items() if not passed]
    return {
        "planned_seed_pairs": planned,
        "minimum_required_fraction": floor,
        "counts": counts,
        "fractions": fractions,
        "passed_by_criterion": passed_by_criterion,
        "gate_passed": not failed,
        "failed_criteria": failed,
        "claim_role": (
            "fixed-denominator operational gate; never a post-hoc attrition filter"
        ),
    }


def paired_passive_differences(
    trials: Iterable[Mapping], *, condition: str
) -> list[dict]:
    """Pair descriptive fixed-target outcomes for the passive negative control."""
    grouped: dict[tuple[int, str, int], list[Mapping]] = defaultdict(list)
    for row in trials:
        if str(row.get("condition")) != str(condition):
            continue
        strategy = str(row.get("strategy"))
        if strategy in STRATEGIES:
            grouped[
                (int(row["seed"]), strategy, int(row.get("trajectory", 0)))
            ].append(row)

    paired = []
    for seed in sorted({key[0] for key in grouped}):
        fisher_trajectories = {
            key[2] for key in grouped if key[0] == seed and key[1] == "fisher"
        }
        rsb_trajectories = {
            key[2] for key in grouped if key[0] == seed and key[1] == "rsb"
        }
        matched = sorted(fisher_trajectories & rsb_trajectories)
        if not matched:
            continue

        def path_average(strategy: str, trajectory: int, key: str) -> float:
            values = np.asarray([
                float(row[key])
                for row in grouped[(seed, strategy, trajectory)]
            ], dtype=float)
            values = values[np.isfinite(values)]
            return float(np.mean(values)) if values.size else float("nan")

        def paired_path_mean(key: str) -> tuple[float, int]:
            differences = []
            for trajectory in matched:
                fisher = path_average("fisher", trajectory, key)
                rsb = path_average("rsb", trajectory, key)
                if np.isfinite(fisher) and np.isfinite(rsb):
                    differences.append(rsb - fisher)
            return (
                float(np.mean(differences)) if differences else float("nan"),
                len(differences),
            )

        rmst, rmst_count = paired_path_mean("restricted_mean_time")
        task_auc, task_count = paired_path_mean("robust_task_auc")

        paired.append({
            "seed": seed,
            "condition": str(condition),
            "fisher_trajectory_count": len(fisher_trajectories),
            "rsb_trajectory_count": len(rsb_trajectories),
            "matched_trajectory_count": len(matched),
            "maintenance_rmst_matched_count": rmst_count,
            "task_auc_matched_count": task_count,
            "maintenance_rmst_difference": rmst,
            "task_auc_difference": task_auc,
        })
    return paired


def analyze_co_primary_endpoints(
    trials: Iterable[Mapping], *, condition: str, config: Mapping, seed: int
) -> dict:
    """Evaluate the three co-primary endpoints and their IUT conjunction."""
    paired = paired_seed_differences(trials, condition=condition)
    confidence = float(config["confidence"])
    bootstrap = int(config["bootstrap"])
    nominal_margin = float(config["task_noninferiority_margin"])
    disturbed_margin = float(config.get(
        "disturbed_task_noninferiority_margin", nominal_margin
    ))
    minimum_pairs = int(config.get("minimum_evaluation_seeds", 3))
    keys = (
        "nominal_task_difference",
        "active_recovery_advantage",
        "disturbed_task_difference",
    )
    analyses: dict[str, dict] = {}
    for index, key in enumerate(keys):
        values = [float(row[key]) for row in paired]
        finite_values = [value for value in values if np.isfinite(value)]
        bounds = _bootstrap_mean_bounds(
            finite_values, confidence, bootstrap, seed + 10_003 * (index + 1)
        )
        interval, lower_bound = bounds if bounds is not None else (None, None)
        analyses[key] = {
            "estimate": float(np.mean(finite_values)) if finite_values else None,
            "confidence_interval": list(interval) if interval is not None else None,
            "one_sided_lower_bound": lower_bound,
            "n_seed_pairs": len(finite_values),
            "n_candidate_seed_pairs": len(values),
        }

    identifiable = bool(
        all(
            analyses[key]["n_seed_pairs"] >= minimum_pairs
            and analyses[key]["one_sided_lower_bound"] is not None
            for key in keys
        )
    )
    nominal_pass = bool(
        identifiable
        and analyses["nominal_task_difference"]["one_sided_lower_bound"]
        > -nominal_margin
    )
    recovery_pass = bool(
        identifiable
        and analyses["active_recovery_advantage"]["one_sided_lower_bound"] > 0.0
    )
    disturbed_task_pass = bool(
        identifiable
        and analyses["disturbed_task_difference"]["one_sided_lower_bound"]
        > -disturbed_margin
    )
    return {
        "condition": str(condition),
        "paired_seed_rows": paired,
        "n_seed_pairs": len(paired),
        "identifiable": identifiable,
        "task_noninferiority_margin": nominal_margin,
        "disturbed_task_noninferiority_margin": disturbed_margin,
        "nominal_task_noninferiority_supported": nominal_pass,
        "active_recovery_superiority_supported": recovery_pass,
        "disturbed_task_noninferiority_supported": disturbed_task_pass,
        "intersection_union_supported": bool(
            nominal_pass and recovery_pass and disturbed_task_pass
        ),
        "endpoints": analyses,
    }


def analyze_command_endpoints(
    trials: Iterable[Mapping], *, condition: str, config: Mapping, seed: int,
    nominal_rows: Iterable[Mapping] | None = None,
    planned_seed_pairs: int | None = None,
) -> dict:
    """Evaluate command authority with an endpoint-specific cohort contract.

    Nominal task non-inferiority uses every paired finite baseline, independent
    of whether a command trajectory can be executed.  Continuous command
    tracking, command-period task performance, and RSB task retention use
    jointly observed controller-on/off paths.  The fixed planned denominator is
    reported for every endpoint.
    """
    trial_rows = list(trials)
    command_paired = paired_command_differences(
        trial_rows, condition=condition
    )
    nominal_paired = paired_nominal_task_differences(
        trial_rows if nominal_rows is None else nominal_rows
    )
    nominal_by_seed = {
        int(row["seed"]): float(row["nominal_task_difference"])
        for row in nominal_paired
    }
    paired = []
    for raw in command_paired:
        row = dict(raw)
        row["nominal_task_difference"] = nominal_by_seed.get(
            int(row["seed"]), float("nan")
        )
        paired.append(row)
    confidence = float(config["confidence"])
    bootstrap = int(config["bootstrap"])
    nominal_margin = float(config["task_noninferiority_margin"])
    disturbed_margin = float(config.get(
        "disturbed_task_noninferiority_margin", nominal_margin
    ))
    retention_margin = float(config.get(
        "task_retention_margin", disturbed_margin
    ))
    minimum_pairs = int(config.get("minimum_evaluation_seeds", 3))
    planned = int(
        planned_seed_pairs
        if planned_seed_pairs is not None
        else max(len(nominal_paired), len(command_paired))
    )
    sources = {
        "nominal_task_difference": nominal_paired,
        "active_tracking_advantage": command_paired,
        "disturbed_task_difference": command_paired,
        "rsb_task_retention": command_paired,
    }
    keys = tuple(sources)
    analyses: dict[str, dict] = {}
    for index, key in enumerate(keys):
        values = [float(row[key]) for row in sources[key]]
        finite_values = [value for value in values if np.isfinite(value)]
        bounds = _bootstrap_mean_bounds(
            finite_values, confidence, bootstrap, seed + 10_003 * (index + 1)
        )
        interval, lower_bound = bounds if bounds is not None else (None, None)
        analyses[key] = {
            "estimate": float(np.mean(finite_values)) if finite_values else None,
            "confidence_interval": list(interval) if interval is not None else None,
            "one_sided_lower_bound": lower_bound,
            "n_seed_pairs": len(finite_values),
            "n_observed_candidate_seed_pairs": len(values),
            "n_planned_seed_pairs": planned,
            "observed_fraction_of_planned": (
                float(len(finite_values) / planned) if planned > 0 else None
            ),
        }

    identifiable_by_endpoint = {
        key: bool(
            analyses[key]["n_seed_pairs"] >= minimum_pairs
            and analyses[key]["one_sided_lower_bound"] is not None
        )
        for key in keys
    }
    identifiable = bool(all(identifiable_by_endpoint.values()))
    nominal_pass = bool(
        identifiable_by_endpoint["nominal_task_difference"]
        and analyses["nominal_task_difference"]["one_sided_lower_bound"]
        > -nominal_margin
    )
    authority_pass = bool(
        identifiable_by_endpoint["active_tracking_advantage"]
        and analyses["active_tracking_advantage"]["one_sided_lower_bound"] > 0.0
    )
    disturbed_task_pass = bool(
        identifiable_by_endpoint["disturbed_task_difference"]
        and analyses["disturbed_task_difference"]["one_sided_lower_bound"]
        > -disturbed_margin
    )
    retention_pass = bool(
        identifiable_by_endpoint["rsb_task_retention"]
        and analyses["rsb_task_retention"]["one_sided_lower_bound"]
        > -retention_margin
    )

    supporting = {}
    for index, key in enumerate((
        "command_occupancy_advantage", "task_retention_difference"
    )):
        values = np.asarray([
            float(row.get(key, float("nan"))) for row in command_paired
        ], dtype=float)
        values = values[np.isfinite(values)]
        bounds = _bootstrap_mean_bounds(
            values,
            confidence,
            bootstrap,
            seed + 70_021 + 10_003 * index,
        )
        interval, lower_bound = bounds if bounds is not None else (None, None)
        supporting[key] = {
            "estimate": float(np.mean(values)) if values.size else None,
            "confidence_interval": list(interval) if interval is not None else None,
            "one_sided_lower_bound": lower_bound,
            "n_seed_pairs": int(values.size),
            "claim_role": "supporting_not_in_intersection_union_test",
        }
    return {
        "condition": str(condition),
        "estimand": (
            "[RSB(off-on) - Fisher(off-on)] time-normalized symmetric-KL "
            "tracking loss"
        ),
        "paired_seed_rows": paired,
        "paired_command_seed_rows": command_paired,
        "paired_nominal_seed_rows": nominal_paired,
        "n_seed_pairs": len(command_paired),
        "n_nominal_seed_pairs": len(nominal_paired),
        "n_planned_seed_pairs": planned,
        "endpoint_cohort_contract": (
            "nominal task uses all paired finite baselines; command authority "
            "and command-period task outcomes use jointly observed on/off "
            "command paths"
        ),
        "identifiable": identifiable,
        "identifiable_by_endpoint": identifiable_by_endpoint,
        "task_noninferiority_margin": nominal_margin,
        "disturbed_task_noninferiority_margin": disturbed_margin,
        "task_retention_margin": retention_margin,
        "nominal_task_noninferiority_supported": nominal_pass,
        "active_tracking_superiority_supported": authority_pass,
        "disturbed_task_noninferiority_supported": disturbed_task_pass,
        "rsb_task_retention_supported": retention_pass,
        "intersection_union_supported": bool(
            nominal_pass and authority_pass and disturbed_task_pass
            and retention_pass
        ),
        "endpoints": analyses,
        "supporting_endpoints": supporting,
    }


def covariance_aware_power(
    paired_rows: Sequence[Mapping], *, margin: float,
    disturbed_margin: float | None = None,
    retention_margin: float | None = None, confidence: float,
    target_power: float, max_pairs: int, simulations: int, seed: int
) -> dict:
    """Approximate IUT power from the paired endpoint covariance.

    The diagnostic uses a multivariate-normal approximation to the seed-level
    differences.  It is a planning instrument, not a substitute for the final
    paired bootstrap analysis.
    """
    if len(paired_rows) < 3:
        return {"status": "insufficient_pilot_seed_pairs", "recommended_pairs": None}
    robust_margin = float(margin if disturbed_margin is None else disturbed_margin)
    active_key = (
        "active_tracking_advantage"
        if paired_rows and "active_tracking_advantage" in paired_rows[0]
        else "active_recovery_advantage"
    )
    endpoint_names = [
        "nominal_task_difference", active_key, "disturbed_task_difference"
    ]
    rows = [
        [
            float(row["nominal_task_difference"]) + float(margin),
            float(row[active_key]),
            float(row["disturbed_task_difference"]) + robust_margin,
        ]
        for row in paired_rows
    ]
    if paired_rows and "rsb_task_retention" in paired_rows[0]:
        retained_margin = float(
            robust_margin if retention_margin is None else retention_margin
        )
        endpoint_names.append("rsb_task_retention")
        for values, row in zip(rows, paired_rows):
            values.append(float(row["rsb_task_retention"]) + retained_margin)
    data = np.asarray(rows, dtype=float)
    data = data[np.all(np.isfinite(data), axis=1)]
    if data.shape[0] < 3:
        return {"status": "insufficient_finite_pilot_seed_pairs", "recommended_pairs": None}
    mean = np.mean(data, axis=0)
    covariance = np.cov(data, rowvar=False, ddof=1)
    covariance = np.atleast_2d(covariance)
    covariance += np.eye(data.shape[1]) * max(
        1e-12, float(np.trace(covariance)) * 1e-10
    )
    variances = np.clip(np.diag(covariance), 1e-12, None)
    z = NormalDist().inv_cdf(float(confidence))
    rng = np.random.default_rng(seed)
    curve = []
    recommended = None
    for n_pairs in range(3, int(max_pairs) + 1):
        sample_means = rng.multivariate_normal(
            mean, covariance / float(n_pairs), size=int(simulations)
        )
        lower = sample_means - z * np.sqrt(variances / float(n_pairs))[None, :]
        power = float(np.mean(np.all(lower > 0.0, axis=1)))
        curve.append({"n_pairs": n_pairs, "estimated_joint_power": power})
        if recommended is None and power >= float(target_power):
            recommended = n_pairs
    return {
        "status": "estimated",
        "pilot_pairs": int(data.shape[0]),
        "active_endpoint": active_key,
        "endpoint_order": endpoint_names,
        "adjusted_effect_mean": mean.tolist(),
        "paired_covariance": covariance.tolist(),
        "target_power": float(target_power),
        "recommended_pairs": recommended,
        "curve": curve,
    }


def claim_status(
    analysis: Mapping, *, selection_certified: bool, confirmatory: bool,
    reliability_certified: bool = True,
) -> str:
    """Machine-readable status for the prescription-level claim."""
    if (
        not selection_certified
        or not bool(analysis.get("identifiable", False))
        or not reliability_certified
    ):
        return "unresolved"
    if not confirmatory:
        return "diagnostic_only"
    return (
        "supported"
        if bool(analysis.get("intersection_union_supported", False))
        else "not_supported"
    )
