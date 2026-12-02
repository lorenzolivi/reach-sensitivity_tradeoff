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

ROOT = Path(__file__).resolve().parents[2]


def _require_synthetic(dataset):
    if dataset != "synthetic":
        raise ValueError("decoupling requires the synthetic dataset")


def configuration(profile="smoke", device="auto", seed=None, *, dataset="synthetic"):
    """Own fixed settings, intentionally independent of campaign profiles/gates."""
    if profile not in {"smoke", "full"}:
        raise ValueError("profile must be smoke or full")
    _require_synthetic(dataset)
    seed = DEFAULT_SEED if seed is None else seed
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
    cfg["task_design"] = task_design(cfg)
    branches = 2 + 2*len(cfg["amplitudes"])
    cfg["budget"] = dict(maximum_optimizer_updates=len(cfg["control_values"])*cfg["replicas"]*
                         (cfg["train_steps"] + 2*cfg["measurement_steps"] + branches*max(cfg["response_times"])))
    cfg["scope"] = (
        "Prospectively specified finite-time directional replication in z=log(eta_G), one learned kernel task. "
        "All-neuron transport spectrum, fixed-interval conditional tail; no optimizer-gradient selection. "
        "Leading GELR decay-time estimate under bounded optimizer amplitudes and zeroth-order gate transport; "
        "not a reconstruction of the full lag-dependent GELR profile, full gradient or full-law Fisher. "
        "No stationary-gain, infinite-support divergence, reach or operational-control claim."
    )
    return cfg


def measure(state, cfg, budget, path):
    _require_synthetic(cfg.get("dataset", "synthetic"))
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
    burn = cfg["task_design"]["burnin_input_steps"]
    with torch.no_grad():
        x, y = shared.batch(cfg, state["device"], state["seed"] + 40000000)
        mse = torch.mean((state["model"](x)[:, burn:, 0] - y[:, burn:, 0])**2)
    row["task_score"] = 1 - float(mse.cpu()) / cfg["task_design"]["reference_variances"][0]
    return row


def source_hashes(dataset="synthetic"):
    _require_synthetic(dataset)
    files = ["rstlib/experiments/rnn_decoupling.py", "diagnostics/rnn_decoupling.py",
             "rstlib/analysis/plot_rnn_decoupling.py",
             "rstlib/analysis/plot_fisher_estimators.py", "rstlib/analysis/plotting.py",
             "rstlib/experiments/rnn_command.py", "rstlib/experiments/emergent.py",
             "rstlib/experiments/decoupling_rnn.py", "rstlib/core/rnn_command.py",
             "rstlib/core/measurement.py", "rstlib/core/decoupling_inference.py", "rstlib/core/decoupling_population.py", "rstlib/core/forced_spectrum.py",
             "rstlib/core/strategy_comparison.py", "rstlib/core/io_utils.py"]
    return {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files}


def validate_run(cfg, output):
    """Check immutable inputs and campaign freshness without allocating a device or writing."""
    output = Path(output)
    _require_synthetic(cfg.get("dataset", "synthetic"))
    if (output/"resolved_config.json").exists():
        raise FileExistsError("diagnostic already initialized; no overwrite or implicit resume")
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


def run(cfg, output):
    """Each seed trains one network per control; later seeds never depend on earlier failures."""
    output = Path(output)
    validate_run(cfg, output)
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
                    numpy_version=np.__version__, source_sha256=source_hashes(),
                    seed_rule="same seed across controls; disjoint replica minibatch-seed ranges",
                    planned_networks=len(cfg["control_values"])*cfg["replicas"], scope=cfg["scope"])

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

    def persist(status="running"):
        write_csv(output/"windows.csv", rows)
        write_json(output/"failures.json", {"failures": failures, "networks": networks})
        metadata.update(status=status, wall_seconds=time.monotonic()-started,
                        completed_updates=budget.completed, attempted_updates=budget.attempted,
                        reserved_updates=budget.used, maximum_updates=budget.maximum,
                        n_windows=len(rows), n_numerical_failures=len(failures))
        metadata["timing"] = dict(timing,
            scope="Measurement includes its optimizer updates, spectral probes and task scoring; analysis time excluded.")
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
    parser.add_argument("--dataset", choices=("synthetic",), default="synthetic")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--plan-only", action="store_true", help="print sample-size assumptions and budget; no training or files")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        cfg = configuration(args.profile, args.device, args.seed, dataset=args.dataset)
    except (ValueError, FileNotFoundError, KeyError) as error:
        parser.error(str(error))
    if not 0 <= cfg["seed"] or replica_seed(cfg, cfg["replicas"]-1) >= 2**31-50000000:
        parser.error("seed outside supported range")
    if args.plan_only:
        print(json.dumps(plan(cfg), indent=2))
        return
    output = (args.output_dir or ROOT/"results"/decoupling_run_name(args.profile)).resolve()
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
