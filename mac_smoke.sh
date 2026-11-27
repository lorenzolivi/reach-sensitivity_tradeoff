#!/usr/bin/env bash
# Local execution checks using paper experiment numbers; never a full campaign.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
COMMAND="${1:---help}"
MODE=""
DATASET="${X_DATASET:-synthetic}"
CLI_DATASET=""
DATA_PATH="${X_DATA_PATH:-}"
PREFLIGHT=0

usage() {
    cat <<'EOF'
Usage: ./mac_smoke.sh <exp1|exp2|mps|all> [--dataset synthetic|electricity] [--data-path FILE] [--preflight] [--dry-run]

  exp1  Paper Experiment 1: decoupling smoke, CPU, then plots
  exp2  Paper Experiment 2: acquisition/maintenance smoke, CPU, then plots
  mps   Brief synthetic MPS training/measurement compatibility check
  all   Run exp1 and exp2 sequentially; synthetic also runs mps

PYTHON selects the interpreter (default: python).
--dataset selects the dataset explicitly; X_DATASET supplies the default when
set, otherwise synthetic is used. Conflicting declarations are rejected.
Electricity uses prepared data/electricity.npz by default; --data-path or
X_DATA_PATH selects another prepared archive with its companion .json manifest.
--preflight runs a shorter electricity execution check in separate folders.
MAC_SMOKE_OUTPUT optionally selects the results parent; relative paths are
resolved from the repository root. The default is results/. Each experiment
uses its official folder, including its dataset and smoke/preflight role.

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
        --preflight) PREFLIGHT=1; shift ;;
        --data-path)
            [[ "$#" -ge 2 && -n "$2" ]] || { echo "Error: --data-path requires a file." >&2; exit 2; }
            DATA_PATH="$2"; shift 2 ;;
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
for spec in ${X_RNN_SET:-}; do
    if [[ "$spec" == rnn_arm.dataset=* && "${spec#*=}" != "$DATASET" ]]; then
        echo "Error: rnn_arm.dataset conflicts with the selected smoke dataset; use --dataset explicitly." >&2
        exit 2
    fi
done
case "$DATASET" in
    synthetic|electricity) ;;
    *) echo "Error: dataset must be synthetic or electricity." >&2; exit 2 ;;
esac
if [[ "$DATASET" == "electricity" ]]; then
    [[ "$COMMAND" != "mps" ]] || { echo "Error: the MPS compatibility check is synthetic only." >&2; exit 2; }
    DATA_PATH="${DATA_PATH:-$SCRIPT_DIR/data/electricity.npz}"
    case "$DATA_PATH" in /*) ;; *) DATA_PATH="$SCRIPT_DIR/$DATA_PATH" ;; esac
    [[ -f "$DATA_PATH" && -f "${DATA_PATH%.*}.json" ]] || { echo "Error: prepared electricity data or its JSON manifest is missing: $DATA_PATH" >&2; exit 2; }
elif [[ "$PREFLIGHT" == "1" || -n "$DATA_PATH" ]]; then
    echo "Error: --preflight and --data-path apply only to electricity." >&2; exit 2
fi
ROLE="smoke"
[[ "$PREFLIGHT" == "1" ]] && ROLE="preflight"
OUTPUT="${MAC_SMOKE_OUTPUT:-results}"
case "$OUTPUT" in /*) ;; *) OUTPUT="$SCRIPT_DIR/$OUTPUT" ;; esac
DECOUPLING="$OUTPUT/exp1_decoupling_smoke"
[[ "$DATASET" == "electricity" ]] && DECOUPLING="$OUTPUT/exp1_decoupling_electricity_${ROLE}"
MAINTENANCE="$OUTPUT/exp2_acquisition_maintenance_smoke"
[[ "$DATASET" == "electricity" ]] && MAINTENANCE="$OUTPUT/exp2_acquisition_maintenance_electricity_${ROLE}"

archive_for() {
    case "$1" in
        exp1) printf '%s\n' "$DECOUPLING" ;;
        exp2) printf '%s\n' "$MAINTENANCE" ;;
        mps) printf '%s\n' "$OUTPUT/mps_check" ;;
    esac
}
REQUESTED=("$COMMAND")
if [[ "$COMMAND" == "all" ]]; then
    REQUESTED=(exp1 exp2)
    [[ "$DATASET" == "synthetic" ]] && REQUESTED+=(mps)
fi

print_command() { printf '  '; printf '%q ' "$@"; printf '\n'; }
dispatch_one() {
    case "$1" in
        exp1)
            echo "Paper Exp1: $DATASET decoupling, CPU $ROLE and analysis"
            local decoupling_args=(-m diagnostics.rnn_decoupling --profile smoke --device cpu --dataset "$DATASET" --output-dir "$DECOUPLING")
            [[ "$DATASET" == "electricity" ]] && decoupling_args+=(--data-path "$DATA_PATH")
            [[ "$PREFLIGHT" == "1" ]] && decoupling_args+=(--preflight)
            print_command "$PY" "${decoupling_args[@]}"
            if [[ "$MODE" != "--dry-run" ]]; then
                "$PY" "${decoupling_args[@]}"
            fi
            ;;
        exp2)
            echo "Paper Exp2: $DATASET acquisition/maintenance, CPU $ROLE and analysis"
            # rst.sh exp1 is the historical command for paper Experiment 2.
            local maintenance_env=(DEVICE=cpu FOREGROUND=1 X_DATASET="$DATASET" RESULTS_DIR="$OUTPUT" PYTHON="$PY")
            [[ "$DATASET" == "electricity" ]] && maintenance_env+=(X_DATA_PATH="$DATA_PATH" X_ELECTRICITY_PREFLIGHT="$PREFLIGHT")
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
    echo "Scope: local $DATASET execution checks; task=$1; role=$ROLE; manuscript export disabled."
    dispatch_one "$1" || exit "$?"
    echo "[done] Requested check and its analysis completed."
    echo "Read the saved numerical-failure and diagnostic reports before interpreting outputs."
)
for requested in "${REQUESTED[@]}"; do
    archive="$(archive_for "$requested")"
    log="$OUTPUT/launch_$(basename "$archive").log"
    # Check and retain the pipeline status before moving its log, including when
    # the workload fails before it can initialize its own output directory.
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
