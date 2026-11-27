"""Fixed trained-RNN decoupling experiment; no campaign inputs or selection."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from rstlib.core.io_utils import decoupling_run_name, write_csv, write_json
from rstlib.core.decoupling_inference import (
    DEFAULT_REPLICAS, DEFAULT_SEED, REPLICA_SEED_STRIDE, REPLICATION_CONTRACT,
    plan, primary_time, replica_seed, seed_ranges_overlap,
)
from rstlib.core.rnn_command import task_design
from rstlib.experiments import rnn_command as shared

ELECTRICITY_SEED = DEFAULT_SEED + 60000000
ELECTRICITY_CONTRACT = "electricity_single_head_decoupling_development_v1"
ELECTRICITY_FULL_CONTRACT = "electricity_single_head_decoupling_validation_v1"
ROOT = Path(__file__).resolve().parents[2]
ELECTRICITY_FULL_PROTOCOL = ROOT/"protocols/exp1/electricity_full.json"
ELECTRICITY_FULL_KEYS = frozenset(("seed", "replicas", "hidden_size", "batch_size", "train_steps",
    "measurement_steps", "measurement_snapshots", "probe_batch_size", "probe_scored_steps",
    "rayleigh_samples", "bootstrap", "control_values", "amplitudes", "response_times",
    "primary_response_time", "forecast_score_batches"))


def full_protocol(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    declared = json.loads(raw)
    if (type(declared.get("schema_version")) is not int or declared.get("schema_version") != 1 or declared.get("status") != "declared_full_validation"
            or declared.get("experiment") != "exp1_decoupling" or declared.get("dataset") != "electricity"
            or declared.get("profile") != "full" or declared.get("workflow_contract") != ELECTRICITY_FULL_CONTRACT
            or declared.get("training_partition") != "train" or declared.get("spectral_partition") != "probe"
            or declared.get("forecast_score_partition") != "test"
            or declared.get("no_outcome_adaptation") is not True or declared.get("no_automatic_retries") is not True
            or set(declared.get("overrides", {})) != ELECTRICITY_FULL_KEYS):
        raise ValueError("invalid declared electricity Exp1 full protocol")
    settings = declared["overrides"]
    expected = dict(replicas=32,hidden_size=64,batch_size=4,train_steps=2048,
        measurement_steps=8,measurement_snapshots=4,probe_batch_size=4,probe_scored_steps=128,
        rayleigh_samples=64,bootstrap=3000,control_values=[.003,.009,.027,.081],
        amplitudes=[.04,.08],response_times=[200,800,2400],primary_response_time=800,forecast_score_batches=128)
    if any(settings[key] != value or (type(value) is int and type(settings[key]) is not int)
           for key, value in expected.items()):
        raise ValueError("full electricity Exp1 protocol differs from the reviewed fixed design")
    seed = settings["seed"]
    if type(seed) is not int or not 0 <= seed < 2**31-100000000:
        raise ValueError("invalid full electricity seed")
    return declared, raw, hashlib.sha256(raw).hexdigest(), str(path)


def configuration(profile="smoke", device="auto", seed=None, *, dataset="synthetic",
                  data_path=None, preflight=False, protocol_path=None):
    """Own fixed settings, intentionally independent of campaign profiles/gates."""
    if profile not in {"smoke", "full"}:
        raise ValueError("profile must be smoke or full")
    if dataset not in {"synthetic", "electricity"}:
        raise ValueError("unsupported dataset; no synthetic fallback")
    electricity_full = dataset == "electricity" and profile == "full"
    if protocol_path is not None and not electricity_full:
        raise ValueError("--protocol applies only to full electricity Exp1")
    declared = None
    if electricity_full:
        declared, protocol_bytes, protocol_digest, protocol_source = full_protocol(protocol_path or ELECTRICITY_FULL_PROTOCOL)
        if seed is not None and seed != declared["overrides"]["seed"]:
            raise ValueError("full electricity seed must be declared in its protocol")
        seed = declared["overrides"]["seed"]
    if preflight and (profile != "smoke" or dataset != "electricity"):
        raise ValueError("preflight is a bounded electricity smoke check only")
    if data_path is not None and dataset != "electricity":
        raise ValueError("data_path requires dataset=electricity")
    seed = (ELECTRICITY_SEED if dataset == "electricity" else DEFAULT_SEED) if seed is None else seed
    full = profile == "full"
    cfg = dict(
        profile=profile, seed=seed, device=device, num_threads=1, replicas=DEFAULT_REPLICAS if full else 2,
        replica_seed_stride=REPLICA_SEED_STRIDE,
        inference_contract=REPLICATION_CONTRACT, primary_response_time=800 if full else 32,
        alpha=.05, minimum_resolution_fraction=.9,
        control_values=[.003, .009, .027, .081], amplitudes=[.04, .08], sham_step=1e-6,
        response_times=[200, 800, 2400] if full else [8, 32, 96],
        hidden_size=1024 if full else 64, train_steps=1800 if full else 64,
        input_dim=1, batch_size=8 if full else 4, recurrent_scale=.7,
        gate_input_scale=.1, gate_recurrent_scale=.1, tau_init_max=1000.,
        learning_rate=.003, weight_decay=.01, adaptive_readouts=False,
        # Both helper target columns are identical; only the first head trains.
        task_time_constant=3., reach_task_time_constant=3., task_burnin_times=10.,
        scored_input_steps=128, kappa_act=.0025, drift_width_act=.5,
        zeta_star_act=-3.1073040492110957, actuator_dt=1.,
        actuator_tau_min=1., actuator_tau_max=10000.,
        increment_sample_interval=16, increment_max_snapshots=16, closure_beta_max=2.,
        measurement_steps=32 if full else 8, measurement_snapshots=4,
        probe_batch_size=8 if full else 4, probe_scored_steps=128, rayleigh_samples=64,
        decoupling_population="all_neurons",
        measurement_estimand="active_tail_interval", tau_min=10., tau_max=120000.,
        minimum_active_units=16, minimum_tail_units=16,
        beta_resolution_floor=.02, beta_fit_upper=2., family_ks_tolerance=.15,
        # Required by shared measurement diagnostics, never used as selection gates.
        stationarity_ks_tolerance=.05, max_lambda_central_ratio=100.,
        max_boundary_hit_fraction=.1, epsilon_place=.01, confidence=.95,
        bootstrap=3000 if full else 500,
    )
    if electricity_full:
        cfg.update(declared["overrides"])
    if dataset == "electricity":
        from rstlib.core.real_data import SPLITS, load_dataset, sha256, validate_forecast_config
        path = Path(data_path or ROOT/"data/electricity.npz").resolve()
        cfg.update(dataset=dataset, data_path=str(path), input_dim=8,
            dataset_contract=ELECTRICITY_CONTRACT, execution_role="preflight" if preflight else "smoke",
            real_train_split="train", real_probe_split="probe", real_score_split="development",
            # The shared runtime has two target columns; only readout zero trains.
            forecast_horizons=[6, 6], forecast_context_hours=168, forecast_score_hours=168,
            trained_readout_indices=[0], trained_forecast_horizons_hours=[6],
            unused_readout_role="frozen duplicate 6-hour target; never scored or reported",
            final_test_partition_used=False)
        identity = validate_forecast_config(cfg)
        values, valid, timestamps, metadata = load_dataset(str(path))
        if (metadata.get("dataset") != "electricity"
                or metadata.get("splits") != {key: list(value) for key, value in SPLITS.items()}
                or metadata != json.loads(path.with_suffix(".json").read_text())
                or values.ndim != 2 or valid.shape != values.shape or valid.dtype != np.bool_
                or timestamps.shape != (len(values),) or not values.shape[1]
                or not np.isfinite(values[valid]).all() or not np.isfinite(timestamps).all()
                or not np.all(np.diff(timestamps) == 60)):
            raise ValueError("invalid prepared electricity identity, chronological splits, masks or hourly timestamps")
        if sha256(path) != identity["prepared_sha256"]:
            raise ValueError("prepared electricity data changed after loading")
        cfg["data_identity"] = dict(identity, prepared_path=str(path),
            manifest_sha256=sha256(path.with_suffix(".json")))
        if electricity_full:
            if any(declared["data_identity"].get(key) != cfg["data_identity"].get(key)
                   for key in ("prepared_sha256", "manifest_sha256")):
                raise ValueError("electricity data differ from the declared full protocol")
            cfg.update(dataset_contract=ELECTRICITY_FULL_CONTRACT,execution_role="full_validation",
                final_test_partition_used=True,decoupling_score_split="test",
                electricity_protocol_sha256=protocol_digest,electricity_protocol_source=protocol_source,
                electricity_protocol_snapshot="electricity_full_protocol.json",
                protocol_scope=declared["scope"],task_score_role=declared["task_score_role"],
                used_data_partitions=["train","probe","test"],unused_data_partitions=["development","pilot"])
        if preflight:
            cfg.update(control_values=[.003, .081], replicas=1, train_steps=16,
                measurement_steps=4, response_times=[4, 8, 12], primary_response_time=8,
                bootstrap=100)
    cfg["task_design"] = task_design(cfg)
    if dataset == "electricity":
        cfg["task_design"].update(selection_task="6_hour_forecast", trained_readout_indices=[0],
            trained_forecast_horizons_hours=[6], long_task_role=cfg["unused_readout_role"],
            controller_clock="optimizer_updates")
        if electricity_full:
            cfg["task_design"].update(score_partition="test",forecast_examples_per_score=512,
                forecast_score_role=declared["task_score_role"])
        cfg["probe_window"] = dict(split="probe", warmup_hours=cfg["task_design"]["burnin_input_steps"],
            scored_hours=cfg["probe_scored_steps"],
            total_hours=cfg["task_design"]["burnin_input_steps"]+cfg["probe_scored_steps"])
    branches = 2 + 2*len(cfg["amplitudes"])
    cfg["budget"] = dict(maximum_optimizer_updates=len(cfg["control_values"])*cfg["replicas"]*
                         (cfg["train_steps"] + 2*cfg["measurement_steps"] + branches*max(cfg["response_times"])))
    if electricity_full:
        if (declared.get("maximum_optimizer_updates") != cfg["budget"]["maximum_optimizer_updates"]
                or declared.get("planned_networks") != len(cfg["control_values"])*cfg["replicas"]
                or declared.get("forecast_examples_per_score") != cfg["batch_size"]*cfg["forecast_score_batches"]):
            raise ValueError("full protocol declared counts disagree with its configuration")
        earlier = [dict(seed=ELECTRICITY_SEED,replicas=2,train_steps=64,measurement_steps=8,response_times=[8,32,96]),
                   dict(seed=DEFAULT_SEED,replicas=32,train_steps=1800,measurement_steps=32,response_times=[200,800,2400])]
        for old in earlier:
            old["replica_seed_stride"] = REPLICA_SEED_STRIDE
        if any(seed_ranges_overlap(cfg, old) for old in earlier):
            raise ValueError("full electricity seed bank overlaps prior decoupling banks")
    cfg["scope"] = (
        "Prospectively specified finite-time directional replication in z=log(eta_G), one learned kernel task. "
        "All-neuron transport spectrum, fixed-interval conditional tail; no optimizer-gradient selection. "
        "Leading GELR decay-time estimate under bounded optimizer amplitudes and zeroth-order gate transport; "
        "not a reconstruction of the full lag-dependent GELR profile, full gradient or full-law Fisher. "
        "No stationary-gain, infinite-support divergence, reach or operational-control claim."
    )
    if dataset == "electricity":
        cfg["scope"] = cfg["scope"].replace("one learned kernel task", "one learned 6-hour electricity forecasting task")
        cfg["scope"] += ((" Full fixed-architecture electricity replication. " + declared["task_score_role"] +
            " Final calendar test is scored without fitting, adaptation or outcome-dependent protocol changes. ")
            if electricity_full else (" Development execution check only; final test partition unused. "
            "Forecast skill uses the final output on development windows against a fixed training-only baseline; "
            "forecast hours are distinct from optimizer updates and temporal reach. "
            + ("Bounded preflight with one seed and two endpoint controls; not the complete smoke." if preflight else
               "The second readout is frozen and unused; no 24-hour forecast claim.")))
    return cfg


def measure(state, cfg, budget, path):
    row, arrays = shared.measure(state, cfg, budget, path)
    active = arrays["tau_all"][:, arrays["mask_active"]]
    row["valid"] = bool(row["numerical_resolved"] and row["optimizer_state_complete"]
                        and np.isfinite(active).all() and (active > 0).all())
    row["tau_q95"] = float(np.quantile(active, .95)) if active.size else None
    spectrum_ok = bool(row["optimizer_state_complete"] and active.size
                       and np.isfinite(active).all() and (active > 0).all())
    inside = (active > cfg["tau_min"]) & (active < cfg["tau_max"])
    tilt_ok = bool(spectrum_ok and inside.sum() >= cfg["minimum_active_units"]
                   and inside.any(axis=0).sum() >= cfg["minimum_tail_units"])
    row.update(q95_resolved=spectrum_ok, tilt_resolved=tilt_ok,
               empirical_tilt_information=float(np.var(np.log(active[inside] / cfg["tau_min"])))
               if tilt_ok else None,
               measurement_status=("resolved_law" if row["valid"] else
                                   "law_parameter_out_of_range" if row.get("numerical_failure") == "beta_unresolved"
                                   else "measurement_unresolved"))
    if cfg.get("decoupling_population") == "all_neurons":
        from rstlib.core.decoupling_population import full_population_row
        row = full_population_row(row, arrays, cfg)
    # A held-out task score, not a task-performance or selection gate.
    torch = shared._torch()
    electricity = cfg.get("dataset", "synthetic") == "electricity"
    split = cfg.get("decoupling_score_split", cfg.get("real_score_split", "development"))
    kwargs = {"split": split} if electricity else {}
    burn = cfg["task_design"]["burnin_input_steps"]
    start = -1 if electricity else burn
    errors, windows = 0., 0
    with torch.no_grad():
        for batch_index in range(cfg.get("forecast_score_batches", 1) if electricity else 1):
            x, y = shared.batch(cfg, state["device"], state["seed"]+40000000+batch_index, **kwargs)
            if electricity and split == "test":
                state["final_test_partition_used"] = True
            mse = torch.mean((state["model"](x)[:, start:, 0]-y[:, start:, 0])**2)
            errors += float(mse.cpu())*int(x.shape[0])
            windows += int(x.shape[0])
    row["task_score"] = 1-errors/windows/cfg["task_design"]["reference_variances"][0]
    if electricity:
        row.update(forecast_horizon_hours=6, forecast_score_split=split,
                   forecast_score_windows=windows,
                   task_score_reference="fixed_training_zero_forecast_mse")
    return row


def source_hashes(dataset="synthetic"):
    root = ROOT
    files = ["rstlib/experiments/rnn_decoupling.py", "diagnostics/rnn_decoupling.py",
             "rstlib/analysis/plot_rnn_decoupling.py",
             "rstlib/analysis/plot_fisher_estimators.py", "rstlib/analysis/plotting.py",
             "rstlib/experiments/rnn_command.py", "rstlib/experiments/emergent.py",
             "rstlib/experiments/decoupling_rnn.py", "rstlib/core/rnn_command.py",
             "rstlib/core/measurement.py", "rstlib/core/decoupling_inference.py", "rstlib/core/decoupling_population.py", "rstlib/core/forced_spectrum.py",
             "rstlib/core/strategy_comparison.py", "rstlib/core/io_utils.py"]
    if dataset == "electricity":
        files += ["rstlib/core/real_data.py", "rstlib/analysis/rnn_decoupling_review.py"]
    return {p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in files}


def validate_run(cfg, output):
    """Check immutable inputs and campaign freshness without allocating a device or writing."""
    output = Path(output)
    protocol_snapshot = None
    if (output/"resolved_config.json").exists():
        raise FileExistsError("diagnostic already initialized; no overwrite or implicit resume")
    if cfg.get("dataset") == "electricity":
        from rstlib.core.real_data import sha256
        if (sha256(Path(cfg["data_path"])) != cfg["data_identity"]["prepared_sha256"]
                or sha256(Path(cfg["data_path"]).with_suffix(".json")) != cfg["data_identity"]["manifest_sha256"]):
            raise ValueError("electricity dataset identity changed before run")
        if cfg.get("profile") == "full":
            expected = configuration("full",cfg["device"],dataset="electricity",data_path=cfg["data_path"],
                                     protocol_path=cfg.get("electricity_protocol_source", ELECTRICITY_FULL_PROTOCOL))
            if cfg != expected:
                raise ValueError("full electricity configuration changed after protocol resolution")
            if output.exists() and any(p.name != "run.log" for p in output.iterdir()):
                raise FileExistsError("full electricity requires empty output; no overwrite or implicit resume")
            protocol_snapshot = Path(cfg["electricity_protocol_source"]).read_bytes()
            if hashlib.sha256(protocol_snapshot).hexdigest() != cfg["electricity_protocol_sha256"]:
                raise ValueError("full electricity protocol changed before snapshot")
    primary_time(cfg)
    if cfg.get("replica_seed_stride", 1) <= cfg["train_steps"] + 2*cfg["measurement_steps"] + max(cfg["response_times"]):
        raise ValueError("replica seed stride must separate the complete minibatch-seed ranges")
    if cfg.get("inference_contract") == REPLICATION_CONTRACT and cfg["profile"] == "full":
        development = dict(seed=202609210, replicas=8, train_steps=1800,
                           measurement_steps=32, response_times=[200,800,2400])
        if seed_ranges_overlap(cfg, development):
            raise ValueError("replication seeds overlap the completed development diagnostic")
        # Archive relocation must not hide an earlier use of these seeds.
        previous_configs = {
            path.resolve()
            for prefix in ("exp1_decoupling_", "rnn_decoupling_")
            for path in output.parent.glob(f"{prefix}*/resolved_config.json")
        }
        for path in sorted(previous_configs):
            previous = json.loads(path.read_text())
            if previous.get("profile") == "full" and seed_ranges_overlap(cfg, previous):
                raise ValueError(f"full diagnostic seed overlap with {path}; use a fresh root")
    return protocol_snapshot


def run(cfg, output):
    """Each seed trains one network per control; later seeds never depend on earlier failures."""
    output = Path(output)
    electricity_full = cfg.get("dataset") == "electricity" and cfg.get("profile") == "full"
    protocol_snapshot = validate_run(cfg, output)
    if cfg.get("dataset") == "electricity" and cfg.get("profile") == "full":
        # The exact declaration is persisted before the first test-calendar score.
        output.mkdir(parents=True,exist_ok=True)
        (output/cfg["electricity_protocol_snapshot"]).write_bytes(protocol_snapshot)
    write_json(output/"resolved_config.json", cfg)
    if cfg.get("inference_contract") == REPLICATION_CONTRACT:
        write_json(output/"planning.json", plan(cfg))
    torch = shared._torch()
    torch.set_num_threads(cfg["num_threads"])
    device = shared._select_device(cfg["device"])
    budget = shared.Budget(cfg)
    rows, failures, networks = [], [], []
    started = time.monotonic()
    timing = dict(direct_training_seconds=0., measurement_seconds=0.,
                  direct_training_updates=0, measurement_calls=0)
    metadata = dict(status="running", device=str(device), torch_version=torch.__version__,
                    numpy_version=np.__version__, source_sha256=source_hashes(cfg.get("dataset", "synthetic")),
                    seed_rule="same seed across controls; disjoint replica minibatch-seed ranges",
                    planned_networks=len(cfg["control_values"])*cfg["replicas"], scope=cfg["scope"])
    if cfg.get("dataset") == "electricity":
        metadata.update(dataset="electricity", data_identity=cfg["data_identity"],
            dataset_contract=cfg["dataset_contract"], execution_role=cfg["execution_role"],
            trained_forecast_horizons_hours=[6], final_test_partition_used=cfg["final_test_partition_used"])
        if cfg.get("profile") == "full":
            metadata.update(electricity_protocol_sha256=cfg["electricity_protocol_sha256"],
                            forecast_score_partition="test", task_score_role=cfg["task_score_role"],
                            final_test_partition_planned=True,final_test_partition_used=False)
    if electricity_full:
        sealed_configuration = json.dumps(cfg,sort_keys=True)
        sealed_sources = dict(metadata["source_sha256"])
        sealed_files = {name: hashlib.sha256((output/name).read_bytes()).hexdigest()
                        for name in ("resolved_config.json","planning.json",cfg["electricity_protocol_snapshot"])}
        metadata.update(resolved_config_sha256=sealed_files["resolved_config.json"],
                        planning_sha256=sealed_files["planning.json"],
                        integrity_contract="sealed_source_configuration_protocol_and_tables_v1")

    def timed_train(state, updates):
        tick = time.monotonic()
        completed = budget.completed
        try:
            shared.train(state, updates, cfg, budget)
        finally:
            timing["direct_training_seconds"] += time.monotonic()-tick
            timing["direct_training_updates"] += budget.completed-completed

    def timed_measure(state, path):
        tick = time.monotonic()
        try:
            return measure(state, cfg, budget, path)
        finally:
            timing["measurement_seconds"] += time.monotonic()-tick
            timing["measurement_calls"] += 1
            if electricity_full and state.get("final_test_partition_used",False):
                metadata["final_test_partition_used"] = True

    def persist(status="running"):
        if electricity_full:
            # Refuse changed runtime inputs before replacing any observation table.
            try:
                unchanged = (json.dumps(cfg,sort_keys=True) == sealed_configuration
                    and source_hashes("electricity") == sealed_sources
                    and all(hashlib.sha256((output/name).read_bytes()).hexdigest() == digest
                            for name,digest in sealed_files.items()))
            except OSError:
                unchanged = False
            if not unchanged:
                metadata.update(status="failed",integrity_failure="source, configuration or protocol seal changed")
                write_json(output/"run_metadata.json",metadata)
                raise ValueError("full electricity source, configuration or protocol seal changed")
        write_csv(output/"windows.csv", rows)
        write_json(output/"failures.json", {"failures": failures, "networks": networks})
        metadata.update(status=status, wall_seconds=time.monotonic()-started,
                        completed_updates=budget.completed, attempted_updates=budget.attempted,
                        reserved_updates=budget.used, maximum_updates=budget.maximum,
                        n_windows=len(rows), n_numerical_failures=len(failures))
        metadata["timing"] = dict(timing,
            scope="Measurement includes its optimizer updates, spectral probes and task scoring; analysis time excluded.")
        if electricity_full:
            metadata["artifact_sha256"] = {**sealed_files,
                **{name:hashlib.sha256((output/name).read_bytes()).hexdigest()
                   for name in ("windows.csv","failures.json")}}
        write_json(output/"run_metadata.json", metadata)

    persist()
    print(f"device={device} torch={torch.__version__} maximum_updates={budget.maximum}", flush=True)
    try:
        for index, eta in enumerate(cfg["control_values"]):
            for replica in range(cfg["replicas"]):
                seed = replica_seed(cfg, replica)
                identity = dict(control_index=index, control=eta, replica=replica, seed=seed)
                net = dict(identity, status="running")
                networks.append(net)
                prefix = output/"spectra"/f"c{index}_r{replica}"
                print(f"control={eta} replica={replica+1}/{cfg['replicas']} updates={budget.completed}", flush=True)
                try:
                    initial = shared.new_state(cfg, device, eta, seed)
                    initial.update(failure_prefix=prefix, training_context=dict(stage="origin", **identity))
                    timed_train(initial, cfg["train_steps"])
                    for window in ("early", "origin"):
                        path = prefix.with_name(prefix.name+f"_{window}.npz")
                        row = timed_measure(initial, path)
                        rows.append(dict(identity, branch=window, kick=0., elapsed_updates=0,
                                         spectrum=str(path.relative_to(output)), **row))
                    initial["cohort"] = initial["previous"].copy()
                    branches = [("center", 0.), ("sham", cfg["sham_step"])]
                    branches += [(f"a{a}_{sign:+d}", sign*a) for a in cfg["amplitudes"] for sign in (-1, 1)]
                    for branch, kick in branches:
                        state = shared.clone_state(initial, cfg)
                        state["actuator"].eta_g = eta*math.exp(kick)
                        state.update(failure_prefix=prefix.with_name(prefix.name+f"_{branch}"),
                                     training_context=dict(stage="response", branch=branch, **identity))
                        elapsed = 0
                        for duration in cfg["response_times"]:
                            timed_train(state, duration-elapsed-cfg["measurement_steps"])
                            path = prefix.with_name(prefix.name+f"_{branch}_t{duration}.npz")
                            row = timed_measure(state, path)
                            rows.append(dict(identity, branch=branch, kick=kick, elapsed_updates=duration,
                                             spectrum=str(path.relative_to(output)), **row))
                            elapsed = duration
                        persist()
                    net["status"] = "complete"
                except shared.TrainingNumericsError as error:
                    net["status"] = "numerical_failure"
                    failures.append(dict(identity, details=error.details))
                    print(f"[numerical failure] {error}; retain missing cells, no replacement", flush=True)
                persist()
        persist("complete")
    except BaseException:
        if not metadata.get("integrity_failure"):
            persist("failed")
        raise
    return metadata


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--dataset", choices=("synthetic", "electricity"), default="synthetic",
                        help="Electricity supports development checks and its separately declared full protocol.")
    parser.add_argument("--protocol",type=Path,help="Full electricity declaration; defaults to protocols/exp1/electricity_full.json.")
    parser.add_argument("--data-path", type=Path, help="Prepared electricity NPZ with its JSON identity sidecar.")
    parser.add_argument("--preflight", action="store_true", help="Bounded electricity execution check, separate from the complete smoke.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true", help="print sample-size assumptions and budget; no training or files")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        cfg = configuration(args.profile, args.device, args.seed, dataset=args.dataset,
                            data_path=args.data_path, preflight=args.preflight,protocol_path=args.protocol)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.error(str(error))
    if not 0 <= cfg["seed"] or replica_seed(cfg, cfg["replicas"]-1) >= 2**31-50000000:
        parser.error("seed outside supported range")
    if args.plan_only:
        report = plan(cfg)
        if args.dataset == "electricity":
            report.update(dataset="electricity", execution_role=cfg["execution_role"],
                          task_design=cfg["task_design"], data_identity=cfg["data_identity"],
                          probe_window=cfg["probe_window"], scope=cfg["scope"])
        print(json.dumps(report, indent=2))
        return
    output = (args.output_dir or ROOT/"results"/
              ("exp1_decoupling_electricity_preflight" if args.preflight else
               decoupling_run_name(args.profile, args.dataset))).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("output is nonempty; choose a fresh directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output/"run.log").open("w") as log, redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
        print(f"[start] {datetime.now(timezone.utc).isoformat()} output={output}")
        try:
            run(cfg, output)
            from rstlib.analysis.plot_rnn_decoupling import analyze
            analyze(output)
        except BaseException:
            traceback.print_exc()
            print("[exit] status=1", flush=True)
            raise SystemExit(1)
        print(f"Report: {output/'report.md'}\n[exit] status=0", flush=True)


if __name__ == "__main__":
    main()
