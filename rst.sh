#!/usr/bin/env bash
#
# Data-generation launcher for the Reach--Sensitivity Trade-off paper.
#
#   decoupling: sensitivity decoupling (paper Exp1)
#   maintenance: acquisition/maintenance (paper Exp2)
#   navigation: two-control navigation (paper Exp3)
#
# Usage: ./rst.sh <decoupling|maintenance|navigation|all> [smoke|full] [options]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${OUTDIR:-$SCRIPT_DIR/results}}"
PY="${PYTHON:-python}"
LAUNCH_ARGS=("$@")
COMMAND="${1:-}"
PROFILE="${PROFILE:-smoke}"

usage() {
    cat <<'EOF'
rst.sh - data generation for the Reach--Sensitivity Trade-off

Usage:
    ./rst.sh decoupling  [smoke|full] [--dataset synthetic|electricity]
    ./rst.sh maintenance [smoke|full] [--dataset synthetic|electricity]
    ./rst.sh navigation  [smoke|full] [--dataset synthetic]
    ./rst.sh all         [smoke|full] --dataset electricity

Named tasks generate data; use the same task/dataset with plot_all.sh afterward.
Task definitions are fixed by the selected experiment protocol: filtered targets
for synthetic data, 6h forecasting for electricity decoupling, and joint 6h/24h
forecasting for electricity maintenance. Named electricity maintenance smoke
uses the calibrated smoke protocol; --preflight selects the short execution check.

Options: --device auto|cpu|cuda|mps, --data-path FILE (electricity),
         --results-dir DIR, --foreground, --preflight, --plan-only / --dry-run.
Plan-only checks the Exp1/Exp2 configuration and destination without running
or writing files. For navigation, use its existing X_NAV_STAGE=plan workflow.

Historical aliases retain their meanings: exp0=decoupling, exp1=maintenance,
exp2=navigation. Plain historical exp1 also analyzes after generation. Synthetic
all runs decoupling, maintenance and the selected navigation stage. Electricity all runs
decoupling then maintenance and checks both destinations before either starts.
Maintenance output folders use exp2_acquisition_maintenance_<profile>.
Navigation output folders use exp3_navigation_<stage>_<profile>. Unrenamed
legacy navigation archives remain readable and resumable.

Smoke runs in the foreground; full runs in the background unless FOREGROUND=1.
Both append stdout/stderr to plain-text results/rst_<run-label>_<profile>.log.
Supplementary plan-only previews use plan_<run-label>_<profile>.log instead.
Plain exp1 also runs its analysis; X_RNN_ARM=1 runs the simulation alone.

Settings:
    DEVICE               auto|cpu|cuda|mps (some measurements require cpu/cuda)
    X_RNN_SET            space-separated rnn_arm.key=value maintenance settings
    X_DATASET            synthetic (default), or electricity (paper Exp1/Exp2)
    X_DATA_PATH          prepared electricity .npz (default: data/electricity.npz)
    X_ELECTRICITY_PREFLIGHT 1 runs a bounded electricity smoke execution check
    X_NAV_STAGE          plan|pilot|readout|reach|fiber|precision|exchange|
                         mechanism|development|
                         freeze|validation|lyapunov_extension|reach_extension|
                         front_refinement
    X_NAV_RESUME         1 resumes the same interrupted stage
    X_NAV_SET            space-separated navigation.key=value settings
    X_NAV_SOURCE         saved-checkpoint parent (stage-specific default)
    X_NAV_REACH_SOURCE   fiber/precision pooled-reach parent
    X_NAV_EXCHANGE_SET   exchange-only key=JSON_VALUE settings
    X_NAV_PROTOCOL       explicit supplementary protocol/design JSON
    X_NAV_OUTPUT         supplementary output directory
    X_NAV_EXECUTE        1 executes a supplementary plan (default: plan only)
    X_NAV_PLAN_ONLY      1 explicitly requests a supplementary plan
    X_NAV_CPU_THREADS    positive CPU thread budget for lyapunov_extension (default 1)
    X_NAV_REFINEMENT_PHASE calibration|confirmation (front_refinement only)
    X_NAV_FRONT_SOURCE   verified development Pareto analysis for refinement
    X_NAV_CALIBRATION_SOURCE completed refinement calibration for confirmation

Profiles live in rstlib/profiles.py. RESULTS_DIR optionally redirects results.
Existing navigation outputs are never overwritten. Use X_NAV_RESUME=1 only
for recovery of the same run.
EOF
}

source "$SCRIPT_DIR/pipeline_options.sh"
pipeline_options run "$@"

case "$COMMAND" in
    exp0|exp1|exp2|all) ;;
    --help|-h|help|"") usage; exit 0 ;;
    *) echo "Error: unknown command '$COMMAND'." >&2; usage >&2; exit 2 ;;
esac

case "$PROFILE" in
    smoke|full) ;;
    *) echo "Error: profile must be smoke or full, got '$PROFILE'." >&2; exit 2 ;;
esac

DEVICE="${DEVICE:-}"
ARM_REQUESTED="${X_RNN_ARM+x}"
X_RNN_ARM="${X_RNN_ARM:-1}"
X_DATASET="${X_DATASET:-synthetic}"
X_NAV_STAGE="${X_NAV_STAGE:-plan}"
X_NAV_RESUME="${X_NAV_RESUME:-0}"
# These diagnostics used discarded pilot or separate-fit measurement protocols.
# Keep their archived source identities intact, but never dispatch new runs here.
case "$X_NAV_STAGE" in
    coverage|measurement|scaling|audit)
        echo "Error: X_NAV_STAGE=$X_NAV_STAGE is retired from the Exp3 pipeline. Use the current pooled-reach stages or a declared supplementary protocol." >&2
        exit 2 ;;
esac
for retired in X_NAV_AUDIT_SET X_NAV_CHECK_SET X_NAV_SCALING_SET; do
    if [[ -n "${!retired+x}" ]]; then
        echo "Error: $retired belongs to a retired Exp3 diagnostic." >&2
        exit 2
    fi
done
SUPPLEMENT=0
case "$X_NAV_STAGE" in lyapunov_extension|reach_extension|front_refinement) SUPPLEMENT=1 ;; esac
if [[ -n "${X_NAV_CPU_THREADS+x}" ]]; then
    [[ "$X_NAV_STAGE" == "lyapunov_extension" ]] || { echo "Error: X_NAV_CPU_THREADS requires lyapunov_extension." >&2; exit 2; }
    [[ "$X_NAV_CPU_THREADS" =~ ^[1-9][0-9]*$ ]] || { echo "Error: X_NAV_CPU_THREADS must be a positive integer." >&2; exit 2; }
    if [[ "${DEVICE:-cpu}" == "cuda" && "$X_NAV_CPU_THREADS" != "1" ]]; then
        echo "Error: nondefault X_NAV_CPU_THREADS requires CPU execution." >&2; exit 2
    fi
fi
if [[ "$SUPPLEMENT" == "1" ]]; then
    [[ "$COMMAND" == "exp2" && "$X_DATASET" == "synthetic" ]] || { echo "Error: supplementary stages require synthetic exp2." >&2; exit 2; }
    [[ -n "${X_NAV_PROTOCOL:-}" && -n "${X_NAV_SOURCE:-}" ]] || { echo "Error: set X_NAV_PROTOCOL and X_NAV_SOURCE explicitly." >&2; exit 2; }
    case "${X_NAV_EXECUTE:-0}:${X_NAV_PLAN_ONLY:-0}" in 0:0|0:1|1:0) ;; *) echo "Error: use X_NAV_EXECUTE=1 or X_NAV_PLAN_ONLY=1, not both." >&2; exit 2 ;; esac
    case "${DEVICE:-cpu}" in cpu|cuda|auto) ;; *) echo "Error: supplementary measurements support CPU or CUDA." >&2; exit 2 ;; esac
    [[ -z "${X_NAV_SET:-}${X_NAV_EXCHANGE_SET:-}" ]] || { echo "Error: supplementary settings belong in X_NAV_PROTOCOL." >&2; exit 2; }
    if [[ "$X_NAV_STAGE" == "front_refinement" ]]; then
        [[ -n "${X_NAV_REACH_SOURCE:-}" ]] || { echo "Error: front_refinement requires X_NAV_REACH_SOURCE." >&2; exit 2; }
        case "${X_NAV_REFINEMENT_PHASE:-calibration}" in calibration|confirmation) ;; *) echo "Error: invalid refinement phase." >&2; exit 2 ;; esac
        if [[ "${X_NAV_REFINEMENT_PHASE:-calibration}" == "confirmation" && -z "${X_NAV_CALIBRATION_SOURCE:-}" ]]; then
            echo "Error: confirmation requires X_NAV_CALIBRATION_SOURCE." >&2; exit 2
        fi
    elif [[ -n "${X_NAV_REFINEMENT_PHASE+x}${X_NAV_FRONT_SOURCE+x}${X_NAV_CALIBRATION_SOURCE+x}" ]]; then
        echo "Error: refinement options require front_refinement." >&2; exit 2
    fi
elif [[ -n "${X_NAV_PROTOCOL+x}${X_NAV_OUTPUT+x}${X_NAV_EXECUTE+x}${X_NAV_PLAN_ONLY+x}${X_NAV_REFINEMENT_PHASE+x}${X_NAV_FRONT_SOURCE+x}${X_NAV_CALIBRATION_SOURCE+x}" ]]; then
    echo "Error: supplementary options require a supplementary stage." >&2; exit 2
fi
# Fail early rather than silently treating an old workflow as the current one.
for retired in X_CALIBRATION_ONLY X_REFERENCE_CHECK X_POWER_PILOT X_MECHANISM_PILOT \
    X_RNN_BANK_ONLY X_RNN_BENCHMARK X_RNN_PREPARE_ONLY X_RNN_PROBE_QUALIFY \
    X_RNN_BANK_SOURCE X_CALIBRATION_SOURCE X_PREREGISTERED X_HIDDEN X_CONTROLS \
    X_SELECTION_SEEDS X_EVALUATION_SEEDS X_TRAJECTORIES X_BASE_STEPS X_BLOCKS \
    X_BLOCK_STEPS X_COMMAND_SETTLE X_COMMAND_MEASURE; do
    if [[ -n "${!retired:-}" && "${!retired}" != "0" ]]; then
        echo "Error: $retired belongs to a retired workflow; use the current command and X_RNN_SET." >&2
        exit 2
    fi
done
[[ "$X_RNN_ARM" == "1" ]] || { echo "Error: X_RNN_ARM=0 selected a retired workflow." >&2; exit 2; }
if [[ -n "$ARM_REQUESTED" && "$COMMAND" != "exp1" ]]; then
    echo "Error: X_RNN_ARM applies only to exp1." >&2; exit 2
fi
case "$X_DATASET" in
    synthetic|electricity) ;;
    *) echo "Error: X_DATASET must be synthetic or electricity." >&2; exit 2 ;;
esac
if [[ "$X_DATASET" != "synthetic" && "$COMMAND" == "exp2" ]]; then
    echo "Error: navigation requires synthetic development; electricity is not qualified." >&2; exit 2
fi
case "${X_ELECTRICITY_PREFLIGHT:-0}" in 0|1) ;; *) echo "Error: X_ELECTRICITY_PREFLIGHT must be 0 or 1." >&2; exit 2 ;; esac
if [[ "${X_ELECTRICITY_PREFLIGHT:-0}" == "1" && ( ( "$COMMAND" != "exp0" && "$COMMAND" != "exp1" && "$COMMAND" != "all" ) || "$X_DATASET" != "electricity" || "$PROFILE" != "smoke" ) ]]; then
    echo "Error: X_ELECTRICITY_PREFLIGHT requires electricity smoke." >&2; exit 2
fi
for spec in ${X_RNN_SET:-}; do
    [[ "$spec" == rnn_arm.*=* ]] || { echo "Error: X_RNN_SET accepts only rnn_arm.key=value entries." >&2; exit 2; }
    if [[ "$spec" == rnn_arm.electricity_preflight=* ]]; then
        echo "Error: use X_ELECTRICITY_PREFLIGHT=1 so output and analysis routes agree." >&2; exit 2
    fi
    if [[ "$spec" == rnn_arm.dataset=* && "${spec#*=}" != "$X_DATASET" ]]; then
        echo "Error: rnn_arm.dataset conflicts with X_DATASET; select the dataset explicitly." >&2
        exit 2
    fi
    if [[ "$spec" == rnn_arm.device=* && -n "$DEVICE" && "${spec#*=}" != "$DEVICE" ]]; then
        echo "Error: rnn_arm.device conflicts with DEVICE / --device." >&2; exit 2
    fi
    if [[ "$spec" == rnn_arm.data_path=* && -n "${X_DATA_PATH:-}" && "${spec#*=}" != "$X_DATA_PATH" ]]; then
        echo "Error: rnn_arm.data_path conflicts with X_DATA_PATH / --data-path." >&2; exit 2
    fi
    if [[ "$X_DATASET" == "electricity" && "$PROFILE" == "full" ]]; then
        case "${spec%%=*}" in
            rnn_arm.device|rnn_arm.data_path|rnn_arm.num_threads|rnn_arm.dataset) ;;
            *) echo "Error: electricity full uses its declared protocol; only device, data_path and num_threads may be overridden." >&2; exit 2 ;;
        esac
    fi
done
if [[ "$COMMAND" == "exp2" || ( "$COMMAND" == "all" && "$X_DATASET" == "synthetic" ) ]]; then
    case "$X_NAV_STAGE" in
        plan|pilot|readout|reach|fiber|precision|exchange|mechanism|development|freeze|validation|lyapunov_extension|reach_extension|front_refinement) ;;
        *) echo "Error: invalid X_NAV_STAGE." >&2; exit 2 ;;
    esac
    case "$X_NAV_RESUME" in 0|1) ;; *) echo "Error: X_NAV_RESUME must be 0 or 1." >&2; exit 2 ;; esac
    if [[ "$X_NAV_STAGE" != "exchange" && -n "${X_NAV_EXCHANGE_SET:-}" ]]; then
        echo "Error: X_NAV_EXCHANGE_SET requires X_NAV_STAGE=exchange." >&2; exit 2
    fi
    if [[ "$X_NAV_STAGE" != "fiber" && "$X_NAV_STAGE" != "precision" && "$X_NAV_STAGE" != "front_refinement" && -n "${X_NAV_REACH_SOURCE:-}" ]]; then
        echo "Error: X_NAV_REACH_SOURCE requires X_NAV_STAGE=fiber or precision." >&2; exit 2
    fi
    if [[ "$SUPPLEMENT" == "1" ]]; then
        : # The explicit supplementary protocol was checked above.
    elif [[ "$X_NAV_STAGE" == "exchange" || "$X_NAV_STAGE" == "mechanism" ]]; then
        [[ "$COMMAND" == "exp2" && "$X_DATASET" == "synthetic" ]] || { echo "Error: $X_NAV_STAGE requires synthetic exp2." >&2; exit 2; }
        [[ -z "${X_NAV_SET:-}" ]] || { echo "Error: $X_NAV_STAGE does not use training or historical diagnostic overrides." >&2; exit 2; }
        case "${DEVICE:-auto}" in cpu|cuda|auto) ;; *) echo "Error: $X_NAV_STAGE DEVICE must be cpu, cuda, or auto." >&2; exit 2 ;; esac
        for spec in ${X_NAV_EXCHANGE_SET:-}; do
            [[ "$spec" == *=* && "$spec" != =* ]] || { echo "Error: use key=JSON_VALUE in X_NAV_EXCHANGE_SET." >&2; exit 2; }
        done
    elif [[ "$X_NAV_STAGE" == "readout" || "$X_NAV_STAGE" == "reach" || "$X_NAV_STAGE" == "fiber" || "$X_NAV_STAGE" == "precision" ]]; then
        [[ "$COMMAND" == "exp2" && "$X_DATASET" == "synthetic" ]] || { echo "Error: $X_NAV_STAGE requires synthetic exp2." >&2; exit 2; }
        [[ -z "${X_NAV_SET:-}" ]] || { echo "Error: $X_NAV_STAGE uses its fixed declared recipe; other stage overrides do not apply." >&2; exit 2; }
        case "${DEVICE:-auto}" in cpu|cuda|auto) ;; *) echo "Error: $X_NAV_STAGE DEVICE must be cpu, cuda, or auto." >&2; exit 2 ;; esac
    else
        [[ -z "${X_NAV_SOURCE:-}" ]] || { echo "Error: X_NAV_SOURCE requires a saved-checkpoint follow-up stage." >&2; exit 2; }
        for spec in ${X_NAV_SET:-}; do
            [[ "$spec" == navigation.*=* && "$spec" != navigation.stage=* ]] || { echo "Error: use navigation.key=value in X_NAV_SET and X_NAV_STAGE for the stage." >&2; exit 2; }
            if [[ "$X_NAV_STAGE" == "pilot" && "$spec" == "navigation.pilot_response_branches=center" ]]; then
                echo "Error: the center-only coverage pilot is retired from the Exp3 pipeline." >&2
                exit 2
            fi
        done
    fi
    for legacy in R_HIDDEN R_NUM_BETA R_REPLICAS R_SEQ R_BASE_STEPS R_HORIZON_STEPS R_NUM_LAGS R_N1 R_N2 R_TASK; do
        [[ -z "${!legacy:-}" ]] || { echo "Error: legacy $legacy does not apply to physical Exp3; use X_NAV_SET." >&2; exit 2; }
    done
fi
# An explicit X_RNN_ARM=1 retains the simulation-only invocation.
STANDALONE_EXP1=0
if [[ "$COMMAND" == "exp1" && -z "$ARM_REQUESTED" && "$PIPELINE_NAMED" == "0" ]]; then
    STANDALONE_EXP1=1
fi

if [[ "$COMMAND" == exp0 && -n "${X_RNN_SET:-}" ]]; then
    echo 'Error: X_RNN_SET applies to maintenance; decoupling uses its declared recipe.' >&2; exit 2
fi
if [[ "$PIPELINE_PLAN_ONLY" == 1 && ( "$COMMAND" == exp2 || ( "$COMMAND" == all && "$X_DATASET" == synthetic ) ) ]]; then
    echo 'Error: --plan-only supports decoupling/maintenance; navigation uses X_NAV_STAGE=plan.' >&2; exit 2
fi

S() { printf -- '--set\n%s\n' "$1"; }

exp1_overrides() {
    printf '%s\n' '--rnn-arm' '--dataset' "$X_DATASET"
    [[ "${X_ELECTRICITY_PREFLIGHT:-0}" == "1" ]] && printf '%s\n' '--preflight'
    [[ -n "${X_DATA_PATH:-}" ]] && S "rnn_arm.data_path=$X_DATA_PATH"
    [[ -n "$DEVICE" ]] && S "rnn_arm.device=$DEVICE"
    for spec in ${X_RNN_SET:-}; do S "$spec"; done
    return 0
}

navigation_overrides() {
    printf '%s\n' '--dataset' "$X_DATASET"
    S "navigation.stage=$X_NAV_STAGE"
    [[ "$X_NAV_RESUME" == "1" ]] && printf '%s\n' '--resume'
    [[ -n "$DEVICE" ]] && S "navigation.device=$DEVICE"
    for spec in ${X_NAV_SET:-}; do S "$spec"; done
    return 0
}

decoupling_overrides() {
    printf '%s\n' '--dataset' "$X_DATASET"
    [[ "${X_ELECTRICITY_PREFLIGHT:-0}" == 1 ]] && printf '%s\n' '--preflight'
    [[ -n "${X_DATA_PATH:-}" ]] && printf '%s\n' '--data-path' "$X_DATA_PATH"
    [[ -n "$DEVICE" ]] && printf '%s\n' '--device' "$DEVICE"
    return 0
}

run_one() {
    local exp="$1" modality="$2"; shift 2
    local overrides=()
    while IFS= read -r line; do
        overrides+=("$line")
    done < <("$@")
    [[ "$PIPELINE_PLAN_ONLY" == 1 ]] && overrides+=(--plan-only)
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

run_exp0() { run_one decoupling rnn decoupling_overrides; }
run_exp1() {
    local task=exp1
    [[ "$PIPELINE_NAMED" == 1 || ( "$COMMAND" == all && "$X_DATASET" == electricity ) ]] && task=maintenance
    run_one "$task" rnn exp1_overrides
}

navigation_directory() {
    local stage="$1" canonical candidate physical selected="" resolved=""
    canonical="$RESULTS_DIR/exp3_navigation_${stage}_${PROFILE}/rnn"
    local candidates=("$canonical" "$RESULTS_DIR/exp2_${stage}_${PROFILE}/rnn")
    case "$stage" in
        lyapunov_extension|reach_extension|front_refinement)
            candidates+=("$RESULTS_DIR/exp3_${stage}_${PROFILE}/rnn") ;;
    esac
    for candidate in "${candidates[@]}"; do
        [[ -e "$candidate" ]] || continue
        physical="$(cd -P "$candidate" && pwd -P)" || return $?
        if [[ -n "$selected" && "$physical" != "$resolved" ]]; then
            echo "Error: ambiguous navigation archives: $selected and $candidate; use a results root containing only the intended bank." >&2
            return 2
        fi
        if [[ -z "$selected" ]]; then selected="$candidate"; resolved="$physical"; fi
    done
    printf '%s\n' "${selected:-$canonical}"
}

run_exp2() {
    local stage_output parent_source="${X_NAV_SOURCE:-}" reach_source="${X_NAV_REACH_SOURCE:-}"
    if [[ "$SUPPLEMENT" == "1" && -n "${X_NAV_OUTPUT:-}" ]]; then
        stage_output="$X_NAV_OUTPUT"
    else
        stage_output="$(navigation_directory "$X_NAV_STAGE")" || return $?
    fi
    if [[ -z "$parent_source" ]]; then
        case "$X_NAV_STAGE" in
            exchange|mechanism|readout|reach|fiber|precision)
                parent_source="$(navigation_directory development)" || return $? ;;
        esac
    fi
    if [[ -z "$reach_source" && ( "$X_NAV_STAGE" == "fiber" || "$X_NAV_STAGE" == "precision" ) ]]; then
        reach_source="$(navigation_directory reach)" || return $?
    fi
    if [[ "$SUPPLEMENT" == "1" ]]; then
        local extension_args=(--profile "$PROFILE" --source "$X_NAV_SOURCE"
            --output "$stage_output" --device "${DEVICE:-cpu}")
        local extension_env=("PYTHONPATH=$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}")
        if [[ "$X_NAV_STAGE" == "lyapunov_extension" ]]; then
            local cpu_threads="${X_NAV_CPU_THREADS:-1}"
            extension_args+=(--cpu-threads "$cpu_threads")
            if [[ "${DEVICE:-cpu}" != "cuda" ]]; then
                # Set native library limits before Python imports NumPy/PyTorch.
                # These assignments apply only to this supplementary subprocess.
                extension_env+=("OMP_NUM_THREADS=$cpu_threads" "OMP_THREAD_LIMIT=$cpu_threads"
                    "VECLIB_MAXIMUM_THREADS=$cpu_threads"
                    "OPENBLAS_NUM_THREADS=$cpu_threads" "MKL_NUM_THREADS=$cpu_threads"
                    "BLIS_NUM_THREADS=$cpu_threads")
            fi
        fi
        if [[ "$X_NAV_STAGE" == "front_refinement" ]]; then
            local front_source="${X_NAV_FRONT_SOURCE:-}" development_source
            if [[ -z "$front_source" ]]; then
                development_source="$(navigation_directory development)" || return $?
                front_source="${development_source%/rnn}/pareto_front"
            fi
            extension_args+=(--design "$X_NAV_PROTOCOL" --reach-source "$X_NAV_REACH_SOURCE"
                --front-source "$front_source"
                --stage "${X_NAV_REFINEMENT_PHASE:-calibration}")
            [[ -n "${X_NAV_CALIBRATION_SOURCE:-}" ]] && extension_args+=(--calibration-source "$X_NAV_CALIBRATION_SOURCE")
            [[ "${X_NAV_EXECUTE:-0}" == "1" ]] && extension_args+=(--execute)
        else
            extension_args+=(--protocol "$X_NAV_PROTOCOL")
        fi
        [[ "${X_NAV_EXECUTE:-0}" != "1" ]] && extension_args+=(--plan-only)
        [[ "$X_NAV_RESUME" == "1" ]] && extension_args+=(--resume)
        env "${extension_env[@]}" "$PY" \
            -m "rstlib.experiments.rnn_navigation_${X_NAV_STAGE}" "${extension_args[@]}"
        return
    fi
    if [[ "$X_NAV_STAGE" == "exchange" || "$X_NAV_STAGE" == "mechanism" ]]; then
        local diagnostic_args=(--profile "$PROFILE"
            --source "$parent_source"
            --output "$stage_output"
            --device "${DEVICE:-auto}")
        [[ "$X_NAV_RESUME" == "1" ]] && diagnostic_args+=(--resume)
        local spec
        for spec in ${X_NAV_EXCHANGE_SET:-}; do diagnostic_args+=(--set "$spec"); done
        PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PY" \
            -m "rstlib.experiments.rnn_navigation_${X_NAV_STAGE}" "${diagnostic_args[@]}"
        return
    fi
    if [[ "$X_NAV_STAGE" == "readout" || "$X_NAV_STAGE" == "reach" || "$X_NAV_STAGE" == "fiber" || "$X_NAV_STAGE" == "precision" ]]; then
        local readout_args=(--profile "$PROFILE"
            --source "$parent_source"
            --output "$stage_output"
            --device "${DEVICE:-auto}")
        if [[ "$X_NAV_STAGE" == "fiber" || "$X_NAV_STAGE" == "precision" ]]; then
            readout_args+=(--reach-source "$reach_source")
        fi
        [[ "$X_NAV_RESUME" == "1" ]] && readout_args+=(--resume)
        PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PY" \
            -m "rstlib.experiments.rnn_navigation_${X_NAV_STAGE}" "${readout_args[@]}"
        return
    fi
    run_one exp2 rnn navigation_overrides
}
dispatch() {
    case "$COMMAND" in
        exp0) run_exp0 ;;
        exp1) run_exp1 ;;
        exp2) run_exp2 ;;
        all)
            if [[ "$X_DATASET" == electricity ]]; then run_exp0; run_exp1
            else run_exp0; run_exp1; run_exp2; fi ;;
    esac
}

# Validate all electricity destinations before starting either workload. Named
# individual tasks also reject an existing archive before background/log setup.
if [[ "$PIPELINE_PLAN_ONLY" == 1 ]]; then
    dispatch
    exit 0
fi
if [[ "$PIPELINE_NAMED" == 1 && "$COMMAND" != exp2 || "$COMMAND" == exp0 || ( "$COMMAND" == all && "$X_DATASET" == electricity ) ]]; then
    PIPELINE_PLAN_ONLY=1
    dispatch >/dev/null
    PIPELINE_PLAN_ONLY=0
fi
mkdir -p "$RESULTS_DIR"

RUN_LABEL="$COMMAND"
[[ "$COMMAND" == "exp0" ]] && RUN_LABEL="exp1_decoupling"
[[ "$COMMAND" == "exp1" ]] && RUN_LABEL="exp2_acquisition_maintenance"
[[ "$COMMAND" == "exp2" ]] && RUN_LABEL="exp3_navigation_${X_NAV_STAGE}"
if [[ "$X_DATASET" != "synthetic" ]]; then
    RUN_LABEL="${RUN_LABEL}_$X_DATASET"
fi
LOG_PREFIX="rst"
[[ "$SUPPLEMENT" == "1" && "${X_NAV_EXECUTE:-0}" != "1" ]] && LOG_PREFIX="plan"
LOG="$RESULTS_DIR/${LOG_PREFIX}_${RUN_LABEL}_${PROFILE}.log"
PIDF="$RESULTS_DIR/rst_${RUN_LABEL}_${PROFILE}.pid"
if [[ "${X_ELECTRICITY_PREFLIGHT:-0}" == "1" ]]; then
    LOG="$RESULTS_DIR/${LOG_PREFIX}_${RUN_LABEL}_preflight.log"
    PIDF="$RESULTS_DIR/rst_${RUN_LABEL}_preflight.pid"
fi
export PYTHONUNBUFFERED=1

# Refuse an accidental rerun before advertising a background process. The
# simulation repeats the check under its process lock to close the race.
if [[ "$COMMAND" == "exp2" && "$X_NAV_RESUME" != "1" && ( "$SUPPLEMENT" != "1" || "${X_NAV_EXECUTE:-0}" == "1" ) ]]; then
    if [[ "$SUPPLEMENT" == "1" && -n "${X_NAV_OUTPUT:-}" ]]; then
        navigation_target="$X_NAV_OUTPUT"
    else
        navigation_target="$(navigation_directory "$X_NAV_STAGE")" || exit $?
    fi
    if [[ -e "$navigation_target" ]]; then
        shopt -s nullglob dotglob
        navigation_entries=("$navigation_target"/*)
        shopt -u nullglob dotglob
        if [[ ! -d "$navigation_target" || ${#navigation_entries[@]} -gt 0 ]]; then
            echo "Error: Exp3 output already exists: $navigation_target" >&2
            echo "Preserve or remove the previous stage output before a fresh run; use X_NAV_RESUME=1 only to recover this same run. Existing outputs are never overwritten." >&2
            exit 2
        fi
    fi
fi

run_logged() (
    trap 'status=$?; printf "[exit] status=%s time=%s\n" "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"; exit "$status"' EXIT
    echo "[start] time=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "rst launcher | command=$COMMAND profile=$PROFILE results=$RESULTS_DIR"
    dispatch
    if [[ "$STANDALONE_EXP1" == "1" ]]; then
        echo "[analysis] simulation completed; rendering this campaign's artifacts"
        env X_RNN_ARM=1 RESULTS_DIR="$RESULTS_DIR" PYTHON="$PY" \
            "$SCRIPT_DIR/plot_all.sh" exp1 "$PROFILE"
    fi
    echo "[done] $COMMAND/$PROFILE"
)

run_navigation_logged() {
    # Named pipes work on macOS and Linux without reopening /dev/fd handles.
    # Separate children let TERM stop the workload while tee drains to the log.
    local pipe_dir tee_pid workload_pid workload_status tee_status
    pipe_dir=$(mktemp -d "$RESULTS_DIR/.navigation-log.XXXXXX")
    tee_pid=""; workload_pid=""
    trap 'rm -f "$pipe_dir/workload"; rmdir "$pipe_dir"' EXIT
    stop_navigation_workload() {
        trap '' TERM INT
        if [[ -n "$workload_pid" ]]; then
            # Monitor mode created this dedicated workload group.  Its PGID is
            # exactly the captured job PID, never the caller's process group.
            kill -TERM -- "-$workload_pid" 2>/dev/null || true
            wait "$workload_pid" 2>/dev/null || true
            [[ -z "$tee_pid" ]] || wait "$tee_pid" 2>/dev/null || true
        else
            [[ -z "$tee_pid" ]] || kill -TERM "$tee_pid" 2>/dev/null || true
        fi
        printf '[stop] status=143 time=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
        exit 143
    }
    trap stop_navigation_workload TERM INT
    mkfifo "$pipe_dir/workload"
    tee -a "$LOG" < "$pipe_dir/workload" &
    tee_pid=$!
    # Bash job control gives this one child its own process group on macOS
    # and Linux, without setsid, ps, or dependence on the configured Python.
    set -m
    (set +m; set -e; run_logged) > "$pipe_dir/workload" 2>&1 &
    workload_pid=$!
    set +m
    set +e
    wait "$workload_pid"
    workload_status=$?
    wait "$tee_pid"
    tee_status=$?
    [[ "$workload_status" == "0" ]] && workload_status=$tee_status
    exit "$workload_status"
}

run_navigation_supervised() {
    # The PID advertised by the launcher is this shell. Forward its stop signal
    # to the owned logging supervisor, which stops only its simulation tree.
    local navigation_runner navigation_status
    run_navigation_logged &
    navigation_runner=$!
    trap 'kill -TERM "$navigation_runner" 2>/dev/null || true; wait "$navigation_runner" 2>/dev/null || true; exit 143' TERM INT
    set +e
    wait "$navigation_runner"
    navigation_status=$?
    set -e
    trap - TERM INT
    return "$navigation_status"
}

if [[ "${RST_INTERNAL_RUN:-0}" == "1" ]]; then
    [[ -n "${RST_PID_FILE:-}" ]] && trap 'rm -f "$RST_PID_FILE"' EXIT
    if [[ "$COMMAND" == "exp2" ]]; then run_navigation_supervised; else run_logged; fi
elif [[ "${FOREGROUND:-}" == "1" || "$PROFILE" == "smoke" || ( "$SUPPLEMENT" == "1" && "${X_NAV_EXECUTE:-0}" != "1" ) || ( "$COMMAND" == "exp2" && ( "$X_NAV_STAGE" == "plan" || "$X_NAV_STAGE" == "freeze" ) ) ]]; then
    # Check the log before launching work. pipefail preserves simulation errors,
    # and the pipeline waits for tee to flush before returning to the caller.
    : >> "$LOG"
    echo "  log: $LOG"
    if [[ "$COMMAND" == "exp2" ]]; then run_navigation_supervised; else run_logged 2>&1 | tee -a "$LOG"; fi
else
    if [[ -f "$PIDF" ]] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
        echo "A ${COMMAND}/${PROFILE} run is already in progress (PID $(cat "$PIDF"))." >&2
        exit 1
    fi
    echo "Launching $COMMAND/$PROFILE in background"
    echo "  log: $LOG"
    echo "  pid: $PIDF   (stop: kill \$(cat $PIDF))"
    : >> "$LOG"
    if [[ "$COMMAND" == "exp2" ]]; then
        nohup env RST_INTERNAL_RUN=1 RST_PID_FILE="$PIDF" "$SCRIPT_DIR/rst.sh" "${LAUNCH_ARGS[@]}" >/dev/null 2>&1 &
    else
        nohup env RST_INTERNAL_RUN=1 RST_PID_FILE="$PIDF" "$SCRIPT_DIR/rst.sh" "${LAUNCH_ARGS[@]}" >> "$LOG" 2>&1 &
    fi
    echo "$!" > "$PIDF"
    echo "Started PID $!."
fi
