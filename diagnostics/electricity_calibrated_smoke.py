"""Launch the declared calibrated electricity Exp2 smoke and its PNG analysis.

Run in the foreground on CPU. The protocol is copied byte-for-byte into the
official experiment directory before training; its identity is recorded in the experiment
configuration. Repeating a protocol reproduces its seeds, not a new replication.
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

from rstlib.experiments import rnn_response_electricity as electricity
from rstlib.experiments.electricity_calibrated_smoke import (
    DEFAULT_PROTOCOL, EXPERIMENT_DIRECTORY, IDENTITY_KEYS, OVERRIDE_KEYS,
    prepare_request, write_protocol_snapshot,
)

ROOT = Path(__file__).resolve().parents[1]


def prepare(protocol_path, data_path, output_root):
    output_root = Path(output_root).resolve()
    request, cfg, raw, digest = prepare_request(
        protocol_path, data_path, output_root, runner_path=__file__)
    overrides = json.loads(raw)["overrides"]
    extras = {key: request["rnn_arm"][key] for key in IDENTITY_KEYS}
    command=[sys.executable,str(ROOT/"run.py"),"--experiment","exp1","--modality","rnn",
             "--dataset","electricity","--profile","smoke","--output-root",str(output_root)]
    for key,value in {**overrides,**extras}.items():
        if isinstance(value,list): encoded=",".join(str(v) for v in value)
        elif isinstance(value,bool): encoded=str(value).lower()
        else: encoded=str(value)
        command.extend(("--set",f"rnn_arm.{key}={encoded}"))
    commands=[command,["bash",str(ROOT/"plot_all.sh"),"exp1","smoke"]]
    return cfg,raw,digest,commands


def environment(output_root):
    blocked={"RESULTS_DIR","OUTDIR","DEVICE","PROFILE","FOREGROUND","DPI","MPLCONFIGDIR"}
    env={key:value for key,value in os.environ.items() if not key.startswith("X_") and key not in blocked}
    env.update(X_DATASET="electricity",RESULTS_DIR=str(output_root),PYTHON=sys.executable,
        DEVICE="cpu",FOREGROUND="1",PYTHONUNBUFFERED="1",MPLBACKEND="Agg",DPI="600",
        MPLCONFIGDIR=str(Path(tempfile.gettempdir())/f"rst-matplotlib-{os.getuid()}"),PYTHONPATH=str(ROOT))
    return env


def launch_command(command,env,log):
    with subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,bufsize=1) as process:
        try:
            for line in process.stdout:
                print(line,end="",flush=True)
                log.write(line);log.flush()
            status=process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if status:
        raise subprocess.CalledProcessError(status,command)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=DEFAULT_PROTOCOL)
    parser.add_argument("--data-path",type=Path,default=ROOT/"data/electricity.npz")
    parser.add_argument("--output-root",type=Path,default=ROOT/"results",
                        help="results parent (default: repository results/); the experiment folder must be new")
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args(argv)
    output=args.output_root.resolve()
    archive=output/EXPERIMENT_DIRECTORY
    cfg,raw,digest,commands=prepare(args.protocol,args.data_path,output)
    lines=[f"Output directory: {archive}",f"Protocol SHA256: {digest}",
           f"CPU development smoke; maximum optimizer updates: {cfg['budget']['maximum_optimizer_updates']}",
           "Final calendar test unused; PNG analysis runs automatically at 600 dpi.",
           *["  "+shlex.join(command) for command in commands]]
    for line in lines: print(line,flush=True)
    if args.dry_run:
        print("Dry run: no directories created or subprocesses launched.")
        return
    write_protocol_snapshot(args.protocol, output, cfg, raw, digest, commands=commands)
    with (archive/"launch.log").open("w",buffering=1) as log:
        log.write("\n".join(lines)+"\n")
        try:
            for command in commands: launch_command(command,environment(output),log)
        except BaseException as error:
            log.write(f"[failed] {type(error).__name__}: {error}\n")
            raise
        finally:
            plot_log=output/f"plot_{EXPERIMENT_DIRECTORY}.log"
            if plot_log.exists() or plot_log.is_symlink():
                plot_log.rename(archive/"plot.log")
        line="[done] Calibrated electricity smoke and PNG analysis completed. Inspect the scientific diagnostic report."
        print(line,flush=True);log.write(line+"\n")


if __name__=="__main__": main()
