#!/usr/bin/env bash
# Run local CPU smoke checks and an optional Apple Silicon MPS diagnostic.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
COMMAND="${1:---help}"
MODE=""
DATASET="${X_DATASET:-synthetic}"
CLI_DATASET=""

usage() {
    cat <<'EOF'
Usage: ./mac_smoke.sh <exp1|exp2|mps|all> [--dataset synthetic] [--dry-run]

  exp1  Paper Experiment 1: decoupling smoke, CPU, then plots
  exp2  Paper Experiment 2: acquisition/maintenance smoke, CPU, then plots
  mps   Brief synthetic MPS training/measurement compatibility check
  all   Run exp1, exp2, and mps sequentially

PYTHON selects the interpreter (default: python).
The smoke checks use the synthetic dataset.
MAC_SMOKE_OUTPUT optionally selects the results parent; relative paths are
resolved from the repository root. The default is results/. Each experiment
uses its smoke folder.

--dry-run prints commands and destinations without executing or creating files.
Runs stay in the foreground. Each experiment's launch.log captures its output.
Existing experiment directories are never reused, including interrupted runs.
These are development execution checks, not confirmatory validation.
Other experiment environment overrides are cleared to preserve the smoke recipe.
EOF
}

case "$COMMAND" in
    -h|--help|help) usage; exit 0 ;;
    exp1|exp2|mps|all) ;;
    *) usage >&2; exit 2 ;;
esac
shift
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --dry-run) MODE="--dry-run"; shift ;;
        --dataset)
            [[ "$#" -ge 2 ]] || { echo "Error: --dataset requires a value." >&2; exit 2; }
            if [[ -n "$CLI_DATASET" && "$CLI_DATASET" != "$2" ]]; then
                echo "Error: conflicting --dataset declarations." >&2; exit 2
            fi
            CLI_DATASET="$2"
            if [[ -n "${X_DATASET:-}" && "$X_DATASET" != "$CLI_DATASET" ]]; then
                echo "Error: --dataset conflicts with X_DATASET; choose one dataset explicitly." >&2
                exit 2
            fi
            DATASET="$CLI_DATASET"
            shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
source "$SCRIPT_DIR/pipeline_options.sh"
pipeline_check_dataset "$DATASET"
OUTPUT="${MAC_SMOKE_OUTPUT:-results}"
case "$OUTPUT" in /*) ;; *) OUTPUT="$SCRIPT_DIR/$OUTPUT" ;; esac
DECOUPLING="$OUTPUT/exp1_decoupling_smoke"
MAINTENANCE="$OUTPUT/exp2_acquisition_maintenance_smoke"

archive_for() {
    case "$1" in
        exp1) printf '%s\n' "$DECOUPLING" ;;
        exp2) printf '%s\n' "$MAINTENANCE" ;;
        mps) printf '%s\n' "$OUTPUT/mps_check" ;;
    esac
}
REQUESTED=("$COMMAND")
if [[ "$COMMAND" == "all" ]]; then
    REQUESTED=(exp1 exp2 mps)
fi

print_command() { printf '  '; printf '%q ' "$@"; printf '\n'; }
dispatch_one() {
    case "$1" in
        exp1)
            echo "Paper Exp1: $DATASET decoupling, CPU smoke and analysis"
            local decoupling_args=(-m diagnostics.rnn_decoupling --profile smoke --device cpu --dataset "$DATASET" --output-dir "$DECOUPLING")
            print_command "$PY" "${decoupling_args[@]}"
            if [[ "$MODE" != "--dry-run" ]]; then
                "$PY" "${decoupling_args[@]}"
            fi
            ;;
        exp2)
            echo "Paper Exp2: $DATASET acquisition/maintenance, CPU smoke and analysis"
            # The legacy exp1 alias runs Experiment 2 and plots its results.
            local maintenance_env=(DEVICE=cpu FOREGROUND=1 X_DATASET="$DATASET" RESULTS_DIR="$OUTPUT" PYTHON="$PY")
            print_command env "${maintenance_env[@]}" "$SCRIPT_DIR/rst.sh" exp1 smoke
            if [[ "$MODE" != "--dry-run" ]]; then
                env "${maintenance_env[@]}" "$SCRIPT_DIR/rst.sh" exp1 smoke
            fi
            ;;
        mps)
            echo "Brief MPS compatibility check (synthetic; no CPU fallback)"
            print_command "$PY" -m diagnostics.mac_mps_check --output-dir "$OUTPUT/mps_check"
            if [[ "$MODE" != "--dry-run" ]]; then
                "$PY" -m diagnostics.mac_mps_check --output-dir "$OUTPUT/mps_check"
            fi
            ;;
    esac
}
dispatch() {
    local requested
    for requested in "${REQUESTED[@]}"; do dispatch_one "$requested"; done
}

echo "Output root: $OUTPUT"
if [[ "$MODE" == "--dry-run" ]]; then
    dispatch
    exit 0
fi
command -v "$PY" >/dev/null || { echo "Python interpreter not found: $PY" >&2; exit 2; }
for requested in "${REQUESTED[@]}"; do
    archive="$(archive_for "$requested")"
    log="$OUTPUT/launch_$(basename "$archive").log"
    if [[ -e "$archive" || -L "$archive" || -e "$log" || -L "$log" ]]; then
        echo "Refusing existing experiment directory or launch log: $archive" >&2
        echo "Preserve the existing run before repeating it, or choose another MAC_SMOKE_OUTPUT parent." >&2
        exit 2
    fi
    if [[ "$requested" == "exp2" ]]; then
        for prefix in rst plot; do
            shared_log="$OUTPUT/${prefix}_$(basename "$archive").log"
            if [[ -e "$shared_log" || -L "$shared_log" ]]; then
                echo "Refusing existing experiment log: $shared_log" >&2
                exit 2
            fi
        done
    fi
done
mkdir -p "$OUTPUT"

# Inherited campaign settings must not alter the recipe, skip analysis, or export
# smoke figures into the manuscript. Keep interpreter/environment setup intact.
for variable in $(compgen -v); do
    case "$variable" in X_*|RESULTS_DIR|OUTDIR|DEVICE|PROFILE|FOREGROUND|DPI) unset "$variable" ;; esac
done
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# Keep rendering caches outside the scientific archives; Exp1 and MPS require
# their output directories to be empty or absent when the process starts.
export MPLCONFIGDIR="${TMPDIR:-/tmp}/rst-matplotlib-${UID}"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
cd "$SCRIPT_DIR"

run_logged() (
    trap 'status=$?; printf "[exit] status=%s time=%s\n" "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"; exit "$status"' EXIT
    printf '[start] time=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "Scope: local $DATASET execution checks; task=$1; role=smoke; manuscript export disabled."
    dispatch_one "$1" || exit "$?"
    echo "[done] Requested check and its analysis completed."
    echo "Read the saved numerical-failure and diagnostic reports before interpreting outputs."
)
for requested in "${REQUESTED[@]}"; do
    archive="$(archive_for "$requested")"
    log="$OUTPUT/launch_$(basename "$archive").log"
    # Save the exit status before moving the log into the experiment directory.
    # Create the directory here if the check failed before writing any outputs.
    if run_logged "$requested" 2>&1 | tee "$log"; then status=0; else status=$?; fi
    mkdir -p "$archive"
    mv "$log" "$archive/launch.log"
    if [[ "$requested" == "exp2" ]]; then
        for prefix in rst plot; do
            shared_log="$OUTPUT/${prefix}_$(basename "$archive").log"
            saved_log="$prefix.log"
            [[ "$prefix" == "rst" ]] && saved_log="run.log"
            if [[ -e "$shared_log" || -L "$shared_log" ]]; then
                mv "$shared_log" "$archive/$saved_log"
            fi
        done
    fi
    [[ "$status" == "0" ]] || exit "$status"
done
