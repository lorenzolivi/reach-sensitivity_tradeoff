"""Run the declared electricity full protocols using paper experiment numbers.

Foreground execution, canonical folders, no overwrite or automatic retry.
Use --dry-run on the Mac before launching on the DGX. Full analysis writes
PNG figures alongside its archive and does not publish manuscript figures.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"exp1": "exp1_decoupling_electricity_full",
         "exp2": "exp2_acquisition_maintenance_electricity_full"}


def prepare(experiment, data_path, results_root, device):
    """Validate every requested protocol and destination before any work starts."""
    from diagnostics.rnn_decoupling import configuration
    from rstlib.experiments.rnn_response_electricity_full import default_request, resolved_config

    selected = ["exp1", "exp2"] if experiment == "all" else [experiment]
    results_root, data_path = Path(results_root).resolve(), Path(data_path).resolve()
    plans = []
    for name in selected:
        archive = results_root/NAMES[name]
        log_paths = [results_root/f"{prefix}_{NAMES[name]}.log" for prefix in ("launch", "plot", "rst")]
        if any(p.exists() or p.is_symlink() for p in [archive, *log_paths]):
            raise FileExistsError(f"preserve the existing experiment or log before launching: {archive}")
        if name == "exp1":
            cfg = configuration("full", device, dataset="electricity", data_path=data_path)
            commands = [[sys.executable, "-m", "diagnostics.rnn_decoupling", "--dataset", "electricity",
                         "--profile", "full", "--device", device, "--data-path", str(data_path),
                         "--output-dir", str(archive)]]
            networks = len(cfg["control_values"])*cfg["replicas"]
        else:
            cfg = resolved_config(default_request(data_path=data_path, device=device))
            commands = [[sys.executable, str(ROOT/"run.py"), "--experiment", "exp1", "--dataset", "electricity",
                         "--profile", "full", "--output-root", str(results_root),
                         "--set", f"rnn_arm.device={device}", "--set", f"rnn_arm.data_path={data_path}"],
                        ["bash", str(ROOT/"plot_all.sh"), "exp1", "full"]]
            networks = len(cfg["control_values"])*(cfg["selection_seeds"]+cfg["evaluation_seeds"])
        plans.append(dict(experiment=name, archive=str(archive), commands=commands,
                          planned_networks=networks, hidden_size=cfg["hidden_size"],
                          maximum_optimizer_updates=cfg["budget"]["maximum_optimizer_updates"]))
    return plans


def environment(results_root):
    blocked = {"RESULTS_DIR", "OUTDIR", "DEVICE", "PROFILE", "FOREGROUND", "DPI", "MPLCONFIGDIR"}
    env = {k: v for k, v in os.environ.items() if not k.startswith("X_") and k not in blocked}
    env.update(RESULTS_DIR=str(results_root), X_DATASET="electricity", PYTHON=sys.executable,
               PYTHONUNBUFFERED="1", MPLBACKEND="Agg", FOREGROUND="1", DPI="600",
               MPLCONFIGDIR=str(Path(tempfile.gettempdir())/f"rst-matplotlib-{os.getuid()}"), PYTHONPATH=str(ROOT))
    return env


def execute(command, env, log):
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if status:
        raise subprocess.CalledProcessError(status, command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("exp1", "exp2", "all"))
    parser.add_argument("--data-path", type=Path, default=ROOT/"data/electricity.npz")
    parser.add_argument("--results-root", type=Path, default=ROOT/"results")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dry-run", "--plan-only", dest="dry_run", action="store_true")
    args = parser.parse_args(argv)
    results_root = args.results_root.resolve()
    plans = prepare(args.experiment, args.data_path, results_root, args.device)
    print("Full electricity validation; inference across network seeds, conditional on this dataset.")
    for plan in plans:
        print(json.dumps({k: v for k, v in plan.items() if k != "commands"}, indent=2))
        for command in plan["commands"]:
            print("  "+shlex.join(command))
    if args.dry_run:
        print("Dry run: no training, test scoring, directories or subprocesses.")
        return
    # Fail before creating an archive when the explicitly requested DGX device
    # is unavailable; do not silently change the hardware choice.
    from rstlib.experiments.rnn_command import _select_device
    _select_device(args.device)
    results_root.mkdir(parents=True, exist_ok=True)
    env = environment(results_root)
    for plan in plans:
        archive = Path(plan["archive"])
        active_log = results_root/f"launch_{archive.name}.log"
        # Exp1 requires an empty directory, so retain its launcher log outside
        # the archive only while the process is active.
        owns_log = False
        try:
            with active_log.open("x", buffering=1) as log:
                owns_log = True
                log.write(json.dumps(plan, indent=2)+"\n")
                try:
                    for command in plan["commands"]:
                        execute(command, env, log)
                except BaseException as error:
                    log.write(f"[failed] {type(error).__name__}: {error}\n")
                    raise
                log.write("[done] Full run and saved-data analysis completed.\n")
        finally:
            if owns_log and active_log.exists():
                archive.mkdir(parents=True, exist_ok=True)
                active_log.rename(archive/"launch.log")
                for prefix, saved in (("plot", "plot.log"), ("rst", "run.log")):
                    shell_log = results_root/f"{prefix}_{archive.name}.log"
                    if shell_log.exists():
                        shell_log.rename(archive/saved)


if __name__ == "__main__":
    main()
