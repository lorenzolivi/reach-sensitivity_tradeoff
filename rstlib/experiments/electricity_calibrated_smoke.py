"""Declared electricity maintenance smoke for the main experiment pipeline.

Preparing a request only reads the protocol and prepared dataset. It neither
trains a model nor creates output. The scientific recipe is shared with the
historical diagnostics launcher.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from rstlib.experiments import rnn_response_electricity as electricity
from rstlib.profiles import apply_dataset, load_profile

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL = ROOT / "protocols/exp2/electricity_calibrated_smoke.json"
EXPERIMENT_DIRECTORY = "exp2_acquisition_maintenance_electricity_smoke"
OVERRIDE_KEYS = frozenset(("seed", "train_steps", "frozen_settle_steps", "evaluation_batches",
    "control_values", "fisher_information_cap", "response_times", "command_block_steps",
    "blocks_per_phase", "command_hold_blocks", "energy_budget"))
IDENTITY_KEYS = ("device", "data_path", "electricity_preflight", "electricity_protocol_sha256",
                 "electricity_protocol_path", "electricity_runner_sha256", "electricity_recipe_sha256")


def prepare_request(protocol_path, data_path, output_root, *, device="cpu",
                    num_threads=None, runner_path=None):
    """Return request, resolved config, protocol bytes and digest without writes.

    CPU is part of this development recipe. ``auto`` therefore resolves to CPU.
    ``runner_path`` lets the compatibility launcher retain its own provenance.
    """
    if device not in (None, "auto", "cpu"):
        raise ValueError("the declared calibrated electricity smoke runs on CPU")
    protocol_path, data_path = Path(protocol_path).resolve(), Path(data_path).resolve()
    output_root = Path(output_root).resolve()
    archive = output_root/EXPERIMENT_DIRECTORY
    raw = protocol_path.read_bytes()
    protocol = json.loads(raw)
    if (type(protocol.get("schema_version")) is not int or protocol["schema_version"] != 1
            or protocol.get("dataset") != "electricity" or protocol.get("profile") != "smoke"
            or protocol.get("status") != "development_smoke_ready"):
        raise ValueError("protocol must declare schema 1, electricity, smoke and development_smoke_ready")
    overrides = protocol.get("overrides")
    if not isinstance(overrides, dict) or set(overrides) != OVERRIDE_KEYS:
        raise ValueError("protocol must declare exactly the calibrated smoke override fields")
    for key, value in overrides.items():
        values = value if isinstance(value,list) else [value]
        if not values or any(type(v) not in (int,float) or not math.isfinite(v) for v in values):
            raise ValueError(f"protocol override {key} must contain finite numbers")
        if isinstance(value,list) != (key in {"control_values","response_times"}):
            raise ValueError(f"protocol override {key} has the wrong scalar/list type")
    if overrides["seed"] in {60305001,70305001,80305001}:
        raise ValueError("calibrated smoke must not reuse the earlier smoke or calibration seed banks")
    digest = hashlib.sha256(raw).hexdigest()
    extras = dict(device="cpu", data_path=str(data_path), electricity_preflight=False,
        electricity_protocol_sha256=digest,
        electricity_protocol_path=str(archive/"electricity_calibrated_smoke.json"),
        electricity_runner_sha256=electricity.file_hash(Path(runner_path or __file__)),
        electricity_recipe_sha256=electricity.file_hash(Path(__file__)))
    request = load_profile("smoke")
    apply_dataset(request,"rnn_arm","electricity")
    request["rnn_arm"].update(overrides)
    request["rnn_arm"].update(extras)
    if num_threads is not None:
        if type(num_threads) is not int or num_threads < 1:
            raise ValueError("num_threads must be a positive integer")
        request["rnn_arm"]["num_threads"] = num_threads
    cfg = electricity.resolved_config(request)
    identity = protocol.get("data_identity", {})
    if any(identity.get(key) != cfg["data_identity"][key]
           for key in ("prepared_sha256", "prepared_manifest_sha256")):
        raise ValueError("prepared data differ from the calibrated protocol; a new dataset requires development calibration")
    declared_counts = dict(
        maximum_optimizer_updates=cfg["budget"]["maximum_optimizer_updates"],
        training_updates_before_measurement=cfg["train_steps"]+cfg["frozen_settle_steps"],
        measured_origin_updates=cfg["train_steps"]+cfg["frozen_settle_steps"]+2*cfg["measurement_steps"],
        forecast_examples_per_score=cfg["evaluation_batches"]*cfg["batch_size"],
        acquisition_deadline_updates=cfg["blocks_per_phase"]*cfg["command_block_steps"],
        hold_updates=cfg["command_hold_blocks"]*cfg["command_block_steps"])
    for key, value in declared_counts.items():
        if key in protocol and protocol[key] != value:
            raise ValueError(f"protocol metadata {key} disagrees with its resolved configuration")
    if archive.exists() or archive.is_symlink():
        raise FileExistsError(f"refusing existing experiment directory: {archive}")
    plot_log=output_root/f"plot_{EXPERIMENT_DIRECTORY}.log"
    if plot_log.exists() or plot_log.is_symlink():
        raise FileExistsError(f"refusing existing experiment plot log: {plot_log}")
    return request, cfg, raw, digest


def write_protocol_snapshot(protocol_path, output_root, cfg, raw, digest, *, commands=None):
    """Exclusively create the declared archive and copy its protocol unchanged."""
    if hashlib.sha256(raw).hexdigest() != digest or cfg["electricity_protocol_sha256"] != digest:
        raise ValueError("calibrated smoke protocol identity changed before launch")
    archive = Path(output_root).resolve() / EXPERIMENT_DIRECTORY
    archive.mkdir(parents=True, exist_ok=False)
    (archive / "electricity_calibrated_smoke.json").write_bytes(raw)
    (archive / "launch_plan.json").write_text(json.dumps(dict(
        protocol_sha256=digest, protocol_source=str(Path(protocol_path).resolve()),
        run_role="calibrated_electricity_development_smoke", commands=commands or [],
        maximum_optimizer_updates=cfg["budget"]["maximum_optimizer_updates"],
        source_runner_sha256=cfg["electricity_runner_sha256"],
        source_recipe_sha256=cfg["electricity_recipe_sha256"]), indent=2, sort_keys=True) + "\n")
    return archive
