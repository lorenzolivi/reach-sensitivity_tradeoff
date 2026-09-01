#!/usr/bin/env bash
#
# Data-generation launcher for the Reach--Sensitivity Trade-off paper.
#
#   exp1: active command authority of RSB versus Fisher-only selection
#   exp2: controlled navigation plus empirical Fisher/Lyapunov reductions
#   exp3: analytic endpoint companion
#   emergent: free-gate ecological complement
#
# Usage: ./rst.sh <exp1|exp2|exp3|emergent|all> <smoke|full>

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${OUTDIR:-$SCRIPT_DIR/results}}"
PY="${PYTHON:-python}"
COMMAND="${1:-}"
PROFILE="${2:-${PROFILE:-smoke}}"

usage() {
    cat <<'EOF'
rst.sh - data-generation launcher for the Reach--Sensitivity Trade-off

Usage:
    ./rst.sh exp1     [smoke|full]   RSB versus Fisher-only command comparison
    ./rst.sh exp2     [smoke|full]   unified navigation + boundary reductions
    ./rst.sh exp3     [smoke|full]   analytic endpoint companion
    ./rst.sh emergent [smoke|full]   free-gate ecological complement
    ./rst.sh all      [smoke|full]   run all experiments
    ./rst.sh --help                  show this help

Profiles:
    smoke: reduced, foreground, pipeline-validating setup.
    full:  publication-scale setup, launched in the background.

Optional headline overrides:
    DEVICE               torch device (auto|cpu|cuda|mps)
    X_HIDDEN             Experiment 1 realistic hidden width
    X_CONTROLS           comma-separated Experiment 1 eta_G operating ladder
    X_SELECTION_SEEDS    Experiment 1 operating-domain seeds
    X_EVALUATION_SEEDS   Experiment 1 held-out evaluation seeds
    X_TRAJECTORIES       matched disturbance trajectories per seed
    X_BASE_STEPS         Experiment 1 baseline AdamW updates
    X_BLOCKS             Experiment 1 recovery/audit horizon in blocks
    X_BLOCK_STEPS        AdamW updates per passive-audit block
    X_COMMAND_SETTLE     AdamW settle updates after each command action
    X_COMMAND_MEASURE    AdamW updates in each pooled command measurement
    X_CALIBRATION_ONLY   set to 1 for a strategy-blind Exp1 calibration run
    X_POWER_PILOT        set to 1 for the disjoint full-profile Exp1 power pilot
    R_HIDDEN R_NUM_BETA R_REPLICAS R_SEQ R_BASE_STEPS R_HORIZON_STEPS R_NUM_LAGS
    R_N1 R_N2 R_TASK     Experiment 2 controls
    E_NUM_KNOB E_KNOB E_HIDDEN

The complete smoke/full setup lives in rstlib/profiles.py. Results default to
results/<experiment>_<profile>/<modality>/; set RESULTS_DIR to redirect them.
EOF
    exit 0
}

case "$COMMAND" in
    exp1|exp2|exp3|emergent|all) ;;
    --help|-h|help|"") usage ;;
    *) echo "Error: unknown command '$COMMAND'." >&2; usage ;;
esac

case "$PROFILE" in
    smoke|full) ;;
    *) echo "Error: profile must be smoke or full, got '$PROFILE'." >&2; exit 2 ;;
esac

DEVICE="${DEVICE:-}"
X_HIDDEN="${X_HIDDEN:-}"
X_CONTROLS="${X_CONTROLS:-}"
X_SELECTION_SEEDS="${X_SELECTION_SEEDS:-}"
X_EVALUATION_SEEDS="${X_EVALUATION_SEEDS:-}"
X_TRAJECTORIES="${X_TRAJECTORIES:-}"
X_BASE_STEPS="${X_BASE_STEPS:-}"
X_BLOCKS="${X_BLOCKS:-}"
X_BLOCK_STEPS="${X_BLOCK_STEPS:-}"
X_COMMAND_SETTLE="${X_COMMAND_SETTLE:-}"
X_COMMAND_MEASURE="${X_COMMAND_MEASURE:-}"
X_CALIBRATION_ONLY="${X_CALIBRATION_ONLY:-0}"
X_POWER_PILOT="${X_POWER_PILOT:-0}"

case "$X_CALIBRATION_ONLY" in
    0|1) ;;
    *) echo "Error: X_CALIBRATION_ONLY must be 0 or 1." >&2; exit 2 ;;
esac
case "$X_POWER_PILOT" in
    0|1) ;;
    *) echo "Error: X_POWER_PILOT must be 0 or 1." >&2; exit 2 ;;
esac
if [[ "$X_CALIBRATION_ONLY" == "1" && "$X_POWER_PILOT" == "1" ]]; then
    echo "Error: X_CALIBRATION_ONLY and X_POWER_PILOT are mutually exclusive." >&2
    exit 2
fi
if [[ ( "$X_CALIBRATION_ONLY" == "1" || "$X_POWER_PILOT" == "1" ) && "$COMMAND" != "exp1" ]]; then
    echo "Error: Experiment 1 special run modes require the 'exp1' command." >&2
    exit 2
fi
if [[ "$X_POWER_PILOT" == "1" && "$PROFILE" != "full" ]]; then
    echo "Error: X_POWER_PILOT requires the full profile." >&2
    exit 2
fi

if [[ "$PROFILE" == "smoke" ]]; then
    T_HIDDEN="${T_HIDDEN:-64}";       T_NUM_BETA="${T_NUM_BETA:-7}"
    T_NUM_ETA_J="${T_NUM_ETA_J:-7}";  T_SEEDS="${T_SEEDS:-2}"
    T_REPLICAS="${T_REPLICAS:-2}";    T_BOOTSTRAP="${T_BOOTSTRAP:-20}"
    R_HIDDEN="${R_HIDDEN:-48}";       R_NUM_BETA="${R_NUM_BETA:-5}"
    R_REPLICAS="${R_REPLICAS:-1}"
    R_SEQ="${R_SEQ:-64}";             R_BASE_STEPS="${R_BASE_STEPS:-200}"
    R_HORIZON_STEPS="${R_HORIZON_STEPS:-120}"; R_NUM_LAGS="${R_NUM_LAGS:-5}"
    R_N1="${R_N1:-24}";               R_N2="${R_N2:-48}"
    R_TASK="${R_TASK:-kernel_memory}"
    E_NUM_KNOB="${E_NUM_KNOB:-4}"; E_KNOB="${E_KNOB:-recurrent_scale}"; E_HIDDEN="${E_HIDDEN:-48}"
else
    T_HIDDEN="${T_HIDDEN:-4096}";     T_NUM_BETA="${T_NUM_BETA:-20}"
    T_NUM_ETA_J="${T_NUM_ETA_J:-20}"; T_SEEDS="${T_SEEDS:-8}"
    T_REPLICAS="${T_REPLICAS:-10}";   T_BOOTSTRAP="${T_BOOTSTRAP:-1000}"
    R_HIDDEN="${R_HIDDEN:-1024}";     R_NUM_BETA="${R_NUM_BETA:-12}"
    R_REPLICAS="${R_REPLICAS:-3}"
    R_SEQ="${R_SEQ:-256}";            R_BASE_STEPS="${R_BASE_STEPS:-1500}"
    R_HORIZON_STEPS="${R_HORIZON_STEPS:-800}"; R_NUM_LAGS="${R_NUM_LAGS:-12}"
    R_N1="${R_N1:-64}";               R_N2="${R_N2:-256}"
    R_TASK="${R_TASK:-kernel_memory}"
    E_NUM_KNOB="${E_NUM_KNOB:-12}"; E_KNOB="${E_KNOB:-recurrent_scale}"; E_HIDDEN="${E_HIDDEN:-1024}"
fi

mkdir -p "$RESULTS_DIR"

S() { printf -- '--set\n%s\n' "$1"; }

theory_overrides() {
    S "spectrum.hidden_size=$T_HIDDEN"; S "spectrum.num_beta=$T_NUM_BETA"
    S "control.num_eta_j=$T_NUM_ETA_J"
    S "replication.seeds=$T_SEEDS"; S "replication.replicas=$T_REPLICAS"
    S "replication.bootstrap=$T_BOOTSTRAP"
}

exp1_overrides() {
    if [[ "$X_CALIBRATION_ONLY" == "1" ]]; then
        S "exp1.calibration_only=true"
        S "exp1.power_pilot=false"
        S "exp1.confirmatory=false"
        S "exp1.disturbance_calibration_mode=calibrate"
        S "exp1.command_cadence_calibration_mode=calibrate"
    fi
    if [[ "$X_POWER_PILOT" == "1" ]]; then
        S "exp1.calibration_only=false"
        S "exp1.power_pilot=true"
        S "exp1.confirmatory=false"
        S "exp1.disturbance_calibration_mode=frozen"
        S "exp1.command_cadence_calibration_mode=frozen"
    fi
    [[ -n "$DEVICE" ]] && S "exp1.rnn_device=$DEVICE"
    [[ -n "$X_HIDDEN" ]] && S "exp1.rnn_hidden_size=$X_HIDDEN"
    [[ -n "$X_CONTROLS" ]] && S "exp1.rnn_control_values=$X_CONTROLS"
    [[ -n "$X_SELECTION_SEEDS" ]] && S "exp1.rnn_selection_seeds=$X_SELECTION_SEEDS"
    [[ -n "$X_EVALUATION_SEEDS" ]] && S "exp1.rnn_evaluation_seeds=$X_EVALUATION_SEEDS"
    [[ -n "$X_TRAJECTORIES" ]] && S "exp1.rnn_disturbance_trajectories=$X_TRAJECTORIES"
    [[ -n "$X_BASE_STEPS" ]] && S "exp1.rnn_base_train_steps=$X_BASE_STEPS"
    if [[ -n "$X_BLOCKS" ]]; then
        S "exp1.canonical_recovery_horizon_blocks=$X_BLOCKS"
        S "exp1.rnn_disturbance_horizon_blocks=$X_BLOCKS"
        S "exp1.rnn_recovery_horizon_blocks=$X_BLOCKS"
    fi
    if [[ -n "$X_BLOCK_STEPS" ]]; then
        S "exp1.rnn_disturbance_block_steps=$X_BLOCK_STEPS"
    fi
    [[ -n "$X_COMMAND_SETTLE" ]] && S "exp1.rnn_command_settle_steps=$X_COMMAND_SETTLE"
    [[ -n "$X_COMMAND_MEASURE" ]] && S "exp1.rnn_command_measurement_steps=$X_COMMAND_MEASURE"
}

controlled_overrides() {
    S "controlled.hidden_size=$R_HIDDEN"; S "controlled.num_beta=$R_NUM_BETA"
    S "controlled.num_replicas=$R_REPLICAS"
    S "controlled.sequence_length=$R_SEQ"; S "controlled.base_train_steps=$R_BASE_STEPS"
    S "controlled.horizon_train_steps=$R_HORIZON_STEPS"; S "controlled.num_lags=$R_NUM_LAGS"
    S "controlled.sample_budget_n=$R_N1"; S "controlled.sample_budget_n2=$R_N2"
    S "controlled.task_type=$R_TASK"
    [[ -n "$DEVICE" ]] && S "controlled.device=$DEVICE"
}

emergent_overrides() {
    S "emergent.num_knob=$E_NUM_KNOB"; S "emergent.knob=$E_KNOB"; S "emergent.hidden_size=$E_HIDDEN"
    [[ -n "$DEVICE" ]] && S "emergent.device=$DEVICE"
}

run_one() {
    local exp="$1" modality="$2"; shift 2
    local overrides=()
    while IFS= read -r line; do
        overrides+=("$line")
    done < <("$@")
    echo "------------------------------------------------------------"
    echo "rst: $exp / $modality / $PROFILE"
    echo "------------------------------------------------------------"
    if (( ${#overrides[@]} )); then
        "$PY" "$SCRIPT_DIR/run.py" --experiment "$exp" --modality "$modality" \
            --profile "$PROFILE" --output-root "$RESULTS_DIR" "${overrides[@]}"
    else
        "$PY" "$SCRIPT_DIR/run.py" --experiment "$exp" --modality "$modality" \
            --profile "$PROFILE" --output-root "$RESULTS_DIR"
    fi
}

run_exp1() { run_one exp1 theory exp1_overrides; run_one exp1 rnn exp1_overrides; }
run_exp2() { run_one exp2 theory theory_overrides; run_one exp2 rnn controlled_overrides; }
run_exp3() { run_one exp3 theory theory_overrides; }
run_emergent() { run_one emergent rnn emergent_overrides; }

dispatch() {
    case "$COMMAND" in
        exp1) run_exp1 ;;
        exp2) run_exp2 ;;
        exp3) run_exp3 ;;
        emergent) run_emergent ;;
        all) run_exp1; run_exp2; run_exp3; run_emergent ;;
    esac
}

if [[ "${FOREGROUND:-}" == "1" || "$PROFILE" == "smoke" ]]; then
    echo "rst launcher | command=$COMMAND profile=$PROFILE results=$RESULTS_DIR"
    dispatch
    echo "[done] $COMMAND/$PROFILE"
else
    if [[ "${RST_INTERNAL_RUN:-0}" == "1" ]]; then
        [[ -n "${RST_PID_FILE:-}" ]] && trap 'rm -f "$RST_PID_FILE"' EXIT
        dispatch
        exit 0
    fi
    RUN_LABEL="$COMMAND"
    if [[ "$COMMAND" == "exp1" && "$X_CALIBRATION_ONLY" == "1" ]]; then
        RUN_LABEL="exp1_calibration"
    elif [[ "$COMMAND" == "exp1" && "$X_POWER_PILOT" == "1" ]]; then
        RUN_LABEL="exp1_power_pilot"
    fi
    LOG="$RESULTS_DIR/rst_${RUN_LABEL}_${PROFILE}.log"
    PIDF="$RESULTS_DIR/rst_${RUN_LABEL}_${PROFILE}.pid"
    if [[ -f "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
        echo "A ${COMMAND}/${PROFILE} run is already in progress (PID $(cat "$PIDF"))." >&2
        exit 1
    fi
    echo "Launching $COMMAND/$PROFILE in background"
    echo "  log: $LOG"
    echo "  pid: $PIDF   (stop: kill \$(cat $PIDF))"
    nohup env RST_INTERNAL_RUN=1 RST_PID_FILE="$PIDF" "$SCRIPT_DIR/rst.sh" "$COMMAND" "$PROFILE" > "$LOG" 2>&1 &
    echo "$!" > "$PIDF"
    echo "Started PID $!."
fi
