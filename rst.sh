#!/usr/bin/env bash
#
# Data-generation launcher for the Reach--Sensitivity Trade-off (rst) paper.
#
# The manuscript has three empirical experiments, one per theoretical result,
# each run in two modalities (theory = analytic reference, rnn = trained network):
#   exp1: the susceptibility decoupling (G = ||grad_omega beta|| collapses while
#         the Fisher susceptibility I(beta) diverges)
#   exp2: the navigable Pareto front (move along beta on the 2D reach--Fisher
#         projection P_{R,S}, slope -1/gamma)
#   exp3: the endpoint reductions (det F at beta->0, Lambda at beta->1)
# plus the free-gate "emergent" complement.
#
# Usage:
#   ./rst.sh exp1     [smoke|full]
#   ./rst.sh exp2     [smoke|full]
#   ./rst.sh exp3     [smoke|full]
#   ./rst.sh emergent [smoke|full]
#   ./rst.sh all      [smoke|full]
#
# The optional profile defaults to "smoke". Data is written to
#   results/<exp>_<profile>/<modality>/
# The complete per-profile setup lives in rstlib/profiles.py; the headline knobs
# below override it and are env-overridable for quick sweeps. Plotting is a
# separate stage: ./plot_all.sh <exp> <profile>.
#
# Full runs launch in the background with .log/.pid files next to the results
# folder; smoke runs run in the foreground. Set FOREGROUND=1 to force foreground.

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
    ./rst.sh exp1     [smoke|full]   susceptibility decoupling (theory; rnn planned)
    ./rst.sh exp2     [smoke|full]   navigable Pareto front (theory + controlled rnn)
    ./rst.sh exp3     [smoke|full]   endpoint reductions (theory; rnn planned)
    ./rst.sh emergent [smoke|full]   free-gate ecological complement (rnn)
    ./rst.sh all      [smoke|full]   run exp1, exp2, exp3, emergent sequentially
    ./rst.sh --help                  show this help

Profiles:
    smoke: reduced setup, laptop, pipeline + sign checks (default).
    full:  publication-level setup, GPU/DGX, seeds/replicas/bootstrap.

Headline overrides (env vars; empty = use rstlib/profiles.py default):
    DEVICE                  torch device for rnn runs (auto|cpu|cuda|mps)
    theory : T_HIDDEN T_NUM_BETA T_NUM_ETA_J T_SEEDS T_REPLICAS T_BOOTSTRAP
    exp2/rnn: R_HIDDEN R_NUM_BETA R_SEQ R_BASE_STEPS R_HORIZON_STEPS R_NUM_LAGS
              R_N1 R_N2 R_TASK
    emergent: E_NUM_KNOB E_KNOB E_HIDDEN

Outputs default to results/ under the project root; set RESULTS_DIR to redirect.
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

# --- Headline knobs per profile (env-overridable; passed as --set overrides). --
if [[ "$PROFILE" == "smoke" ]]; then
    T_HIDDEN="${T_HIDDEN:-64}";       T_NUM_BETA="${T_NUM_BETA:-7}";  T_NUM_ETA_J="${T_NUM_ETA_J:-7}"
    T_SEEDS="${T_SEEDS:-2}";          T_REPLICAS="${T_REPLICAS:-2}";  T_BOOTSTRAP="${T_BOOTSTRAP:-20}"
    R_HIDDEN="${R_HIDDEN:-48}";       R_NUM_BETA="${R_NUM_BETA:-4}";  R_SEQ="${R_SEQ:-64}"
    R_BASE_STEPS="${R_BASE_STEPS:-200}"; R_HORIZON_STEPS="${R_HORIZON_STEPS:-120}"
    R_NUM_LAGS="${R_NUM_LAGS:-5}";    R_N1="${R_N1:-24}";             R_N2="${R_N2:-48}"
    R_TASK="${R_TASK:-kernel_memory}"
    E_NUM_KNOB="${E_NUM_KNOB:-4}";    E_KNOB="${E_KNOB:-recurrent_scale}"; E_HIDDEN="${E_HIDDEN:-48}"
else
    T_HIDDEN="${T_HIDDEN:-4096}";     T_NUM_BETA="${T_NUM_BETA:-20}"; T_NUM_ETA_J="${T_NUM_ETA_J:-20}"
    T_SEEDS="${T_SEEDS:-8}";          T_REPLICAS="${T_REPLICAS:-10}"; T_BOOTSTRAP="${T_BOOTSTRAP:-1000}"
    R_HIDDEN="${R_HIDDEN:-1024}";     R_NUM_BETA="${R_NUM_BETA:-12}"; R_SEQ="${R_SEQ:-256}"
    R_BASE_STEPS="${R_BASE_STEPS:-1500}"; R_HORIZON_STEPS="${R_HORIZON_STEPS:-800}"
    R_NUM_LAGS="${R_NUM_LAGS:-12}";   R_N1="${R_N1:-64}";             R_N2="${R_N2:-256}"
    R_TASK="${R_TASK:-kernel_memory}"
    E_NUM_KNOB="${E_NUM_KNOB:-12}";   E_KNOB="${E_KNOB:-recurrent_scale}"; E_HIDDEN="${E_HIDDEN:-1024}"
fi

mkdir -p "$RESULTS_DIR"

# emit one --set arg
S() { printf -- '--set\n%s\n' "$1"; }

theory_overrides() {
    S "spectrum.hidden_size=$T_HIDDEN"; S "spectrum.num_beta=$T_NUM_BETA"
    S "control.num_eta_j=$T_NUM_ETA_J"
    S "replication.seeds=$T_SEEDS"; S "replication.replicas=$T_REPLICAS"
    S "replication.bootstrap=$T_BOOTSTRAP"
}

controlled_overrides() {
    S "controlled.hidden_size=$R_HIDDEN"; S "controlled.num_beta=$R_NUM_BETA"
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
    local ov=()
    mapfile -t ov < <("$@")
    echo "------------------------------------------------------------"
    echo "rst: $exp / $modality / $PROFILE"
    echo "------------------------------------------------------------"
    "$PY" "$SCRIPT_DIR/run.py" --experiment "$exp" --modality "$modality" \
        --profile "$PROFILE" --output-root "$RESULTS_DIR" "${ov[@]}"
}

run_exp1() { run_one exp1 theory theory_overrides; run_one exp1 rnn theory_overrides; }
run_exp2() { run_one exp2 theory theory_overrides; run_one exp2 rnn controlled_overrides; }
run_exp3() { run_one exp3 theory theory_overrides; run_one exp3 rnn theory_overrides; }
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

# Foreground for smoke (fast); background w/ log+pid for full (long).
if [[ "${FOREGROUND:-}" == "1" || "$PROFILE" == "smoke" ]]; then
    echo "rst launcher | command=$COMMAND profile=$PROFILE results=$RESULTS_DIR"
    dispatch
    echo "[done] $COMMAND/$PROFILE"
else
    if [[ "${RST_INTERNAL_RUN:-0}" == "1" ]]; then
        dispatch
        exit 0
    fi
    LOG="$RESULTS_DIR/rst_${COMMAND}_${PROFILE}.log"
    PIDF="$RESULTS_DIR/rst_${COMMAND}_${PROFILE}.pid"
    if [[ -f "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
        echo "A ${COMMAND}/${PROFILE} run is already in progress (PID $(cat "$PIDF"))." >&2
        exit 1
    fi
    echo "Launching $COMMAND/$PROFILE in background"
    echo "  log: $LOG"
    echo "  pid: $PIDF   (stop: kill \$(cat $PIDF))"
    nohup env RST_INTERNAL_RUN=1 "$SCRIPT_DIR/rst.sh" "$COMMAND" "$PROFILE" > "$LOG" 2>&1 &
    echo "$!" > "$PIDF"
    echo "Started PID $!."
fi
