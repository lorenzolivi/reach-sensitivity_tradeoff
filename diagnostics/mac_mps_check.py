"""A tiny, explicit MPS compatibility check of the shared synthetic RNN path.

Seven optimizer updates exercise forward/backward, AdamW, the actuator, four
spectral snapshots, task scoring, and independent clone updates. This is not a
paper experiment, electricity qualification, or a full-workload speed estimate.
The small fixed workload is intended to take seconds, but has no wall-time
guarantee: first-use backend initialization and host scheduling are variable.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from rstlib.core import navigation_storage as storage
from rstlib.experiments import rnn_command as shared
from rstlib.experiments import rnn_response as maintenance
from rstlib.profiles import load_profile


CONTRACT = "mac_mps_shared_rnn_compatibility_v1"
INITIAL_UPDATES = 2
MEASUREMENT_UPDATES = 4
CLONE_UPDATES = 1
TOTAL_UPDATES = INITIAL_UPDATES + MEASUREMENT_UPDATES + CLONE_UPDATES
REPORT_NAME = "mac_mps_check.json"
CHECK_NAMES = ("mps_available", "model_on_mps", "forward_backward_adamw_actuator",
               "spectral_measurement", "task_scoring", "independent_clone_update",
               "source_identity_unchanged")


def configured():
    """Resolve ordinary shared contracts without importing or initializing torch."""
    config = load_profile("smoke")
    config["rnn_arm"].update(device="mps", dataset="synthetic", seed=137261119,
        hidden_size=32, batch_size=2, input_dim=1, train_steps=2, frozen_settle_steps=1,
        task_time_constant=1., reach_task_time_constant=3., task_burnin_times=2.,
        scored_input_steps=8, measurement_steps=MEASUREMENT_UPDATES,
        measurement_snapshots=4, probe_batch_size=2, probe_scored_steps=8,
        evaluation_batches=1, rayleigh_samples=8, tail_bootstrap=8)
    cfg = maintenance.resolved_config(config)
    cfg["budget"] = dict(maximum_optimizer_updates=TOTAL_UPDATES,
        by_stage=dict(initial=INITIAL_UPDATES, spectral_measurement=MEASUREMENT_UPDATES,
                      clone=CLONE_UPDATES), no_automatic_retries_or_ladder_extension=True)
    cfg["run_role"] = "mac_mps_compatibility_only"
    cfg["diagnostic_contract"] = CONTRACT
    return cfg


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {**maintenance.source_hashes(),
        str(Path(__file__).resolve().relative_to(root)): storage._sha_file(Path(__file__))}


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _fingerprint(model):
    result = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous().numpy()
        result.update(name.encode())
        result.update(str(value.dtype).encode())
        result.update(str(value.shape).encode())
        result.update(value.tobytes())
    return result.hexdigest()


def _exercise(torch, device, cfg, checklist):
    """Run only the declared tiny shared workload, never the campaign runner."""
    threads = torch.get_num_threads()
    cpu_rng = torch.get_rng_state()
    mps_rng = torch.mps.get_rng_state()
    stage_seconds = {}
    active = None

    def begin(name):
        nonlocal active
        active = name
        torch.mps.synchronize()
        return time.perf_counter()

    def end(name, started):
        torch.mps.synchronize()
        stage_seconds[name] = time.perf_counter() - started
        checklist[name] = "passed"

    try:
        torch.set_num_threads(1)
        started = begin("model_on_mps")
        state = shared.new_state(cfg, device, cfg["control_values"][1], cfg["seed"])
        if any(p.device.type != "mps" or p.dtype != torch.float32 for p in state["model"].parameters()):
            raise RuntimeError("shared model must reside on MPS in float32")
        budget = shared.Budget(cfg)
        initial_hash = _fingerprint(state["model"])
        end("model_on_mps", started)

        started = begin("forward_backward_adamw_actuator")
        shared.train(state, INITIAL_UPDATES, cfg, budget)
        if (budget.completed != INITIAL_UPDATES or not state["optimizer"].state
                or state["actuator"].n_values == 0 or _fingerprint(state["model"]) == initial_hash):
            raise RuntimeError("shared optimizer or actuator did not advance")
        end("forward_backward_adamw_actuator", started)

        started = begin("spectral_measurement")
        observation, arrays = shared.measure(state, cfg, budget)
        if (budget.completed != INITIAL_UPDATES + MEASUREMENT_UPDATES
                or not observation.get("optimizer_state_complete")
                or np.asarray(arrays["tau_all"]).shape != (cfg["measurement_snapshots"], cfg["hidden_size"])
                or np.asarray(arrays["lambda_all"]).shape != (cfg["hidden_size"],)
                or any(not np.isfinite(arrays[k]).all() or (np.asarray(arrays[k]) <= 0).any()
                       for k in ("tau_all", "lambda_all"))):
            raise RuntimeError("shared spectral/optimizer measurement has invalid numerical arrays")
        end("spectral_measurement", started)

        started = begin("task_scoring")
        scores, _ = shared.score(state, cfg, cfg["seed"] + 40000000)
        if np.asarray(scores).shape != (2,) or not np.isfinite(scores).all():
            raise RuntimeError("shared task scoring did not return two finite scores")
        end("task_scoring", started)

        started = begin("independent_clone_update")
        original_hash = _fingerprint(state["model"])
        cloned = shared.clone_state(state, cfg)
        if (cloned["model"] is state["model"] or cloned["optimizer"] is state["optimizer"]
                or _fingerprint(cloned["model"]) != original_hash):
            raise RuntimeError("shared cloning did not preserve an independent model/optimizer")
        shared.train(cloned, CLONE_UPDATES, cfg, budget)
        if (_fingerprint(state["model"]) != original_hash
                or _fingerprint(cloned["model"]) == original_hash
                or budget.completed != TOTAL_UPDATES
                or state["step"] != INITIAL_UPDATES + MEASUREMENT_UPDATES
                or cloned["step"] != TOTAL_UPDATES):
            raise RuntimeError("clone update changed its parent or violated the tiny update budget")
        end("independent_clone_update", started)
        return dict(completed_optimizer_updates=budget.completed,
            attempted_optimizer_updates=budget.attempted, stage_seconds=stage_seconds,
            task_scores=_clean(scores), spectrum=_clean({k: observation.get(k) for k in
                ("beta_hat", "numerical_resolved", "family_adequate", "optimizer_state_complete", "population_size")}),
            parent_model_sha256=original_hash, cloned_model_sha256=_fingerprint(cloned["model"]),
            scientific_qualification="not_assessed; finite scores and executed spectrum fitting are compatibility checks only")
    except BaseException:
        if active is not None:
            checklist[active] = "failed"
        raise
    finally:
        torch.set_rng_state(cpu_rng)
        torch.mps.set_rng_state(mps_rng)
        torch.set_num_threads(threads)


def _write_report(path, report):
    # Replace the plain JSON report atomically inside this newly owned folder.
    payload = json.dumps(_clean(report), indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(payload)
    temporary.replace(path)


def run(output_dir):
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError("MPS check requires a new output directory; previous checks are never overwritten")
    for parent in output.parents:
        if any((parent/name).is_file() for name in ("network_manifest.json", "network_manifest.json.gz",
                                                  "resolved_config.json", "resolved_config.json.gz")):
            raise ValueError("MPS check output cannot be nested inside an experimental archive")
    cfg, hashes = configured(), source_hashes()
    output.mkdir(parents=True, exist_ok=False)
    report = dict(contract=CONTRACT, status="running", requested_device="mps", device=None,
        started_utc=datetime.now(timezone.utc).isoformat(), source_sha256=hashes,
        config=cfg, checklist={name: "pending" for name in CHECK_NAMES},
        workload=dict(maximum_optimizer_updates=TOTAL_UPDATES, initial_updates=INITIAL_UPDATES,
            measurement_updates=MEASUREMENT_UPDATES, clone_updates=CLONE_UPDATES,
            hidden_size=cfg["hidden_size"], batch_size=cfg["batch_size"],
            training_sequence_steps=cfg["task_design"]["burnin_input_steps"] + cfg["scored_input_steps"],
            spectral_snapshots=cfg["measurement_snapshots"], task_score_batches=cfg["evaluation_batches"]),
        scope="MPS execution compatibility only; no paper campaign, electricity validation, statistical claim or full-runtime projection",
        cpu_fallback=False, output_directory=str(output))
    path = output / REPORT_NAME
    _write_report(path, report)
    started = time.perf_counter()
    try:
        torch = shared._torch()
        report["torch_version"] = str(torch.__version__)
        backend = getattr(torch.backends, "mps", None)
        if backend is None or not backend.is_available():
            report["checklist"]["mps_available"] = "failed"
            raise RuntimeError("MPS is unavailable in this Python process; this explicit GPU check never falls back to CPU")
        report["checklist"]["mps_available"] = "passed"
        device = torch.device("mps")
        report["device"] = str(device)
        report["result"] = _exercise(torch, device, cfg, report["checklist"])
        if source_hashes() != hashes:
            report["checklist"]["source_identity_unchanged"] = "failed"
            raise RuntimeError("shared sources changed while the MPS check was running")
        report["checklist"]["source_identity_unchanged"] = "passed"
        if any(status != "passed" for status in report["checklist"].values()):
            raise RuntimeError("MPS check did not complete every declared compatibility stage")
        report["status"] = "passed"
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report.update(elapsed_seconds=time.perf_counter()-started,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        _write_report(path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run(args.output_dir)
    print(json.dumps(dict(status=report["status"], device=report["device"],
        report=str(Path(report["output_directory"]) / REPORT_NAME),
        elapsed_seconds=report["elapsed_seconds"]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
