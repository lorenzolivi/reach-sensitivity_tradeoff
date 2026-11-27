#!/usr/bin/env bash
# Run the declared nine-origin calibration on CPU, then analyze its saved data.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/run_lyapunov_calibration_cpu.sh [--resume | --plan-only]

Runs the declared Lyapunov development calibration with four CPU threads,
then analyzes its completed archive. It uses the Python interpreter selected
by PYTHON (or python on PATH) and the existing development checkpoints.

  --plan-only  Validate and print the plan without measuring or plotting.
  --resume     Recover the same interrupted measurement, then analyze it.
  --help       Show this message.

The protocol and output directory are fixed. Existing results are not
overwritten. Inherited pipeline overrides are cleared; use --resume explicitly.
EOF
}

resume=0
plan_only=0
for argument in "$@"; do
    case "$argument" in
        --resume) resume=1 ;;
        --plan-only) plan_only=1 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Error: unknown argument: $argument" >&2; usage >&2; exit 2 ;;
    esac
done
if [[ "$resume" == 1 && "$plan_only" == 1 ]]; then
    echo "Error: choose --resume or --plan-only, not both." >&2
    exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# This workflow has fixed inputs and destinations, independent of previous
# commands in the caller's shell. Preserve its explicit Python interpreter.
for inherited_name in ${!X_@}; do
    unset "$inherited_name"
done
unset RESULTS_DIR OUTDIR DEVICE PROFILE FOREGROUND RST_INTERNAL_RUN RST_PID_FILE
export PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 VECLIB_MAXIMUM_THREADS=4
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 BLIS_NUM_THREADS=4
export MPLBACKEND=Agg DPI=600
export MPLCONFIGDIR="${TMPDIR:-/tmp}/rst-lyapunov-calibration-mpl"

active_pid=""
awake_pid=""
stop_workflow() {
    trap '' TERM INT
    if [[ -n "$active_pid" ]]; then
        # Each stage has its own process group. Stop its descendants too;
        # rst.sh forwards termination to its separately supervised workload.
        kill -TERM -- "-$active_pid" 2>/dev/null || true
        wait "$active_pid" 2>/dev/null || true
    fi
    exit 143
}
cleanup() {
    if [[ -n "$awake_pid" ]]; then
        kill "$awake_pid" 2>/dev/null || true
        wait "$awake_pid" 2>/dev/null || true
    fi
}
trap stop_workflow TERM INT
trap cleanup EXIT

run_stage() {
    set -m
    "$@" &
    active_pid=$!
    set +m
    wait "$active_pid"
    active_pid=""
}

if [[ "$plan_only" == 0 ]]; then
    if [[ "$(uname -s)" == Darwin ]]; then
        /usr/bin/caffeinate -i -w "$$" >/dev/null 2>&1 &
        awake_pid=$!
    fi
fi

measurement=(env DEVICE=cpu FOREGROUND=1 X_NAV_STAGE=lyapunov_extension
    X_NAV_CPU_THREADS=4 X_NAV_RESUME="$resume"
    X_NAV_SOURCE=results/exp3_navigation_development_full/rnn
    X_NAV_PROTOCOL=protocols/exp3/lyapunov_calibration.json
    X_NAV_OUTPUT=results/exp3_navigation_lyapunov_calibration_full/rnn)
if [[ "$plan_only" == 1 ]]; then
    measurement+=(X_NAV_PLAN_ONLY=1)
else
    measurement+=(X_NAV_EXECUTE=1)
fi

echo "[calibration workflow started] $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
run_stage "${measurement[@]}" ./rst.sh navigation full
if [[ "$plan_only" == 1 ]]; then
    echo "[plan complete] No measurement or saved-data analysis was launched."
    exit 0
fi
run_stage env X_NAV_STAGE=lyapunov_extension \
    X_NAV_SOURCE=results/exp3_navigation_lyapunov_calibration_full/rnn \
    ./plot_all.sh navigation full
echo "[calibration workflow completed] $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
