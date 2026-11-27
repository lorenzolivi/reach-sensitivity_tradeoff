#!/usr/bin/env bash
#
# Analysis / plotting launcher for the Reach--Sensitivity Trade-off (rst) paper.
# Counterpart to rst.sh:
#   rst.sh       -> generate data
#   plot_all.sh  -> run analysis (if any) and render high-resolution figures
#
# Usage:
#   ./plot_all.sh decoupling [smoke|full] --dataset synthetic|electricity
#   ./plot_all.sh maintenance [smoke|full] --dataset synthetic|electricity
#   ./plot_all.sh navigation [smoke|full]
#   ./plot_all.sh all [smoke|full] --dataset synthetic|electricity
#
# Reads the named experiment folders written by rst.sh and renders PNGs
# back into the same folders (>=400 dpi; 600 dpi for complex figures). The
# consolidated Pareto analysis writes <navigation phase folder>/pareto_front/.
# No data is regenerated. DPI applies to renderers that support that override.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${OUTDIR:-$SCRIPT_DIR/results}}"
PY="${PYTHON:-python}"

export MPLBACKEND="${MPLBACKEND:-Agg}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SCRIPT_DIR/.mplcache}"

COMMAND="${1:-}"
PROFILE="${PROFILE:-smoke}"
X_NAV_STAGE="${X_NAV_STAGE:-plan}"
X_SPECTRAL_REGIME="${X_SPECTRAL_REGIME:-0}"

usage() {
    cat <<'EOF'
plot_all.sh - artifact-only analysis and plotting

Usage:
    ./plot_all.sh decoupling [smoke|full] [options]   Experiment 1
    ./plot_all.sh maintenance [smoke|full] [options]  Experiment 2
    ./plot_all.sh navigation [smoke|full] [options]   Experiment 3
    ./plot_all.sh all [smoke|full] [options]          All supported experiments

Options:
    --dataset synthetic|electricity  Select the archived task/dataset
    --results-dir PATH               Select the results root
    --preflight                      Electricity execution checks (smoke only)
    --dpi 400|600                    Maintenance/navigation figure resolution

Electricity all analyzes decoupling and maintenance; synthetic all also
analyzes the selected navigation stage. Decoupling retains its fixed figure
resolutions. Dataset selection must agree with any inherited X_DATASET.

Historical aliases exp0=decoupling, exp1=maintenance and exp2=navigation
retain their meanings. Figures use >=400 dpi by
default; decoupling keeps its fixed 400/600 dpi renderers. No data are regenerated.
Set X_NAV_STAGE=plan|pilot|readout|reach|fiber|precision|exchange|mechanism|
development|freeze|validation|pareto|lyapunov_extension|
reach_extension|front_refinement for navigation.
Supplementary analysis requires X_NAV_SOURCE pointing to its completed results;
X_NAV_OUTPUT optionally selects the analysis directory (default: source/analysis).
The analysis-only pareto stage uses X_NAV_PARETO_PHASE=development (default)
or validation and writes results/exp3_navigation_<phase>_<profile>/pareto_front/.
X_NAV_PARETO_EXPORT=1 also exports the main PNG panels to latex/figures/ (full only).
X_NAV_PARETO_REPLICATES optionally sets the paired bootstrap count.
Set X_DATASET=electricity for paper Exp1 (exp0) or Exp2 (exp1) electricity analysis.
X_ELECTRICITY_PREFLIGHT=1 selects their separate preflight archives (smoke only).
Set X_SPECTRAL_REGIME=1 with exp0 or exp1 for the saved-spectrum CCDFs.
Decoupling discovers exp1_decoupling_<profile> (also timestamped or legacy
rnn_decoupling_<profile>_* archives); use X_DECOUPLING_SOURCE if several exist.
Maintenance reads exp2_acquisition_maintenance_<profile>/rnn, with a legacy
exp1_rnn_<profile>/rnn fallback. RESULTS_DIR optionally redirects results.
Navigation reads exp3_navigation_<stage>_<profile>/rnn, with a legacy
exp2_<stage>_<profile>/rnn fallback for unrenamed imports.
Logs append to plain-text results/plot_<run-label>_<profile>.log.
EOF
}
source "$SCRIPT_DIR/pipeline_options.sh"
pipeline_options plot "$@"
X_DATASET="${X_DATASET:-synthetic}"
case "$COMMAND" in
    exp0|exp1|exp2|all) ;;
    --help|-h|help|"") usage; exit 0 ;;
    *) echo "Error: unknown command '$COMMAND'." >&2; usage >&2; exit 2 ;;
esac
case "$PROFILE" in smoke|full) ;; *) echo "Error: profile must be smoke or full." >&2; exit 2 ;; esac
case "$X_NAV_STAGE" in
    coverage|measurement|scaling|audit)
        echo "Error: X_NAV_STAGE=$X_NAV_STAGE is retired from the Exp3 pipeline." >&2
        exit 2 ;;
    plan|pilot|readout|reach|fiber|precision|exchange|mechanism|development|freeze|validation|pareto|lyapunov_extension|reach_extension|front_refinement) ;;
    *) echo "Error: invalid X_NAV_STAGE." >&2; exit 2 ;;
esac
for retired in X_NAV_AUDIT_SET X_NAV_CHECK_SET X_NAV_SCALING_SET; do
    if [[ -n "${!retired+x}" ]]; then
        echo "Error: $retired belongs to a retired Exp3 diagnostic." >&2
        exit 2
    fi
done
SUPPLEMENT=0
case "$X_NAV_STAGE" in lyapunov_extension|reach_extension|front_refinement) SUPPLEMENT=1 ;; esac
if [[ "$SUPPLEMENT" == "1" ]]; then
    [[ "$COMMAND" == "exp2" && -n "${X_NAV_SOURCE:-}" ]] || { echo "Error: supplementary plotting requires exp2 and X_NAV_SOURCE." >&2; exit 2; }
    [[ -z "${X_NAV_EXECUTE+x}${X_NAV_PLAN_ONLY+x}${X_NAV_PROTOCOL+x}${X_NAV_RESUME+x}" ]] || { echo "Error: plotting accepts saved results, not measurement execution options." >&2; exit 2; }
elif [[ -n "${X_NAV_OUTPUT+x}" ]]; then
    echo "Error: X_NAV_OUTPUT requires supplementary analysis." >&2; exit 2
fi
case "$X_DATASET" in synthetic|electricity) ;; *) echo "Error: X_DATASET must be synthetic or electricity." >&2; exit 2 ;; esac
case "$X_SPECTRAL_REGIME" in 0|1) ;; *) echo "Error: X_SPECTRAL_REGIME must be 0 or 1." >&2; exit 2 ;; esac
for retired in X_CALIBRATION_ONLY X_POWER_PILOT X_MECHANISM_PILOT X_RNN_BANK_ONLY \
    X_RNN_BENCHMARK X_RNN_PREPARE_ONLY X_RNN_PROBE_QUALIFY; do
    if [[ -n "${!retired:-}" && "${!retired}" != "0" ]]; then
        echo "Error: $retired belongs to a retired workflow." >&2; exit 2
    fi
done
if [[ "${X_RNN_ARM:-1}" != "1" || ( -n "${X_RNN_ARM+x}" && "$COMMAND" != "exp1" ) ]]; then
    echo "Error: X_RNN_ARM=1 applies only to current exp1 analysis." >&2; exit 2
fi
if [[ "$X_DATASET" != "synthetic" && "$COMMAND" != "exp0" && "$COMMAND" != "exp1" && "$COMMAND" != "all" ]]; then
    echo "Error: electricity plotting is available only for decoupling and maintenance." >&2; exit 2
fi
case "${X_ELECTRICITY_PREFLIGHT:-0}" in 0|1) ;; *) echo "Error: X_ELECTRICITY_PREFLIGHT must be 0 or 1." >&2; exit 2 ;; esac
if [[ "${X_ELECTRICITY_PREFLIGHT:-0}" == "1" && ( "$X_DATASET" != "electricity" || "$PROFILE" != "smoke" || ( "$COMMAND" != "exp0" && "$COMMAND" != "exp1" && "$COMMAND" != "all" ) ) ]]; then
    echo "Error: X_ELECTRICITY_PREFLIGHT requires paper Exp1/Exp2 electricity smoke." >&2; exit 2
fi
if [[ "$X_SPECTRAL_REGIME" == "1" &&
      ( ( "$COMMAND" != "exp0" && "$COMMAND" != "exp1" ) || "$X_DATASET" != "synthetic" ) ]]; then
    echo "Error: spectral-regime analysis requires synthetic exp0 or exp1." >&2; exit 2
fi
if [[ "$X_NAV_STAGE" == "pareto" ]]; then
    if [[ "$COMMAND" != "exp2" && "$COMMAND" != "all" ]]; then
        echo "Error: X_NAV_STAGE=pareto applies to exp2 analysis." >&2; exit 2
    fi
    case "${X_NAV_PARETO_PHASE:-development}" in
        development|validation) ;;
        *) echo "Error: X_NAV_PARETO_PHASE must be development or validation." >&2; exit 2 ;;
    esac
    case "${X_NAV_PARETO_EXPORT:-0}" in
        0|1) ;;
        *) echo "Error: X_NAV_PARETO_EXPORT must be 0 or 1." >&2; exit 2 ;;
    esac
    if [[ "${X_NAV_PARETO_EXPORT:-0}" == "1" && "$PROFILE" != "full" ]]; then
        echo "Error: manuscript export requires the full profile." >&2; exit 2
    fi
elif [[ -n "${X_NAV_PARETO_PHASE+x}${X_NAV_PARETO_EXPORT+x}${X_NAV_PARETO_REPLICATES+x}" ]]; then
    echo "Error: X_NAV_PARETO_* settings require X_NAV_STAGE=pareto." >&2; exit 2
fi

mkdir -p "$MPLCONFIGDIR"

decoupling_source() {
    local selected="${X_DECOUPLING_SOURCE:-}" candidate physical count=0
    local suffix="" role="$PROFILE"
    [[ "$X_DATASET" == "electricity" ]] && suffix="_electricity"
    [[ "${X_ELECTRICITY_PREFLIGHT:-0}" == "1" ]] && role="preflight"
    if [[ -z "$selected" ]]; then
        for candidate in "$RESULTS_DIR"/exp1_decoupling${suffix}_"$role" \
                         "$RESULTS_DIR"/exp1_decoupling${suffix}_"$role"_* \
                         "$RESULTS_DIR"/rnn_decoupling${suffix}_"$role"_*; do
            [[ -f "$candidate/windows.csv" ]] || continue
            physical="$(cd -P "$candidate" && pwd -P)" || return $?
            [[ "$physical" == "$selected" ]] && continue
            selected="$physical"
            count=$((count + 1))
        done
        if [[ "$count" != "1" ]]; then
            echo "Error: found $count decoupling $PROFILE archives; set X_DECOUPLING_SOURCE to the intended run directory." >&2
            return 2
        fi
    fi
    if [[ ! -f "$selected/windows.csv" ]]; then
        echo "Error: decoupling source has no windows.csv: $selected" >&2
        return 2
    fi
    (cd -P "$selected" && pwd -P)
}

plot_spectral_regime() {
    local source legacy
    if [[ "$COMMAND" == "exp0" ]]; then
        source="$(decoupling_source)" || return $?
    else
        source="$RESULTS_DIR/exp2_acquisition_maintenance_$PROFILE/rnn"
        legacy="$RESULTS_DIR/exp1_rnn_$PROFILE/rnn"
        if [[ -d "$source" && -d "$legacy" &&
              "$(cd -P "$source" && pwd -P)" != "$(cd -P "$legacy" && pwd -P)" ]]; then
            echo "Error: ambiguous maintenance archives: $source and $legacy; use a results root containing only the intended bank." >&2
            return 2
        fi
        [[ -d "$source" || ! -d "$legacy" ]] || source="$legacy"
        if [[ ! -d "$source" ]]; then
            echo "Error: Exp2 archive does not exist: $source" >&2
            return 2
        fi
        source="$(cd "$source" && pwd)"
    fi
    (cd "$SCRIPT_DIR" && "$PY" -m rstlib.analysis.spectral_regime \
        --experiment "$COMMAND" --run-dir "$source" --dpi "${DPI:-600}")
}

plot_exp0() {
    local source
    source="$(decoupling_source)" || return $?
    if [[ "$X_DATASET" == "electricity" ]]; then
        (cd "$SCRIPT_DIR" && "$PY" -m rstlib.analysis.plot_rnn_decoupling \
            "$source" --dataset electricity)
    else
        (cd "$SCRIPT_DIR" && "$PY" -m rstlib.analysis.plot_rnn_decoupling \
            "$source" --all-neurons)
    fi
}

plot_one() {
    local exp="$1" modality="$2"
    local run_role="standard"
    # This option is ignored outside Exp3. Keep the array nonempty on Bash 3
    # (macOS), where expanding an empty array under nounset raises an error.
    local navigation_stage="$X_NAV_STAGE"
    # Pareto has its own artifact-only entry point. Other experiments in an
    # `all` invocation still pass a recognized, ignored navigation stage.
    [[ "$navigation_stage" == "pareto" ]] && navigation_stage="plan"
    local navigation_args=(--navigation-stage "$navigation_stage")
    if [[ "$exp" == "exp1" && "${X_ELECTRICITY_PREFLIGHT:-0}" == "1" ]]; then
        navigation_args+=(--preflight)
    fi
    [[ "$exp" == "exp1" ]] && run_role="rnn_arm"
    if [[ -n "${DPI:-}" ]]; then
        "$PY" "$SCRIPT_DIR/plot.py" --experiment "$exp" --modality "$modality" \
            --profile "$PROFILE" --results-root "$RESULTS_DIR" \
            --run-role "$run_role" --dataset "$X_DATASET" --dpi "$DPI" "${navigation_args[@]}"
    else
        "$PY" "$SCRIPT_DIR/plot.py" --experiment "$exp" --modality "$modality" \
            --profile "$PROFILE" --results-root "$RESULTS_DIR" \
            --run-role "$run_role" --dataset "$X_DATASET" "${navigation_args[@]}"
    fi
}

plot_exp1() { plot_one exp1 rnn; }
plot_exp2() {
    if [[ "$SUPPLEMENT" == "1" ]]; then
        local extension_args=(--source "$X_NAV_SOURCE" --output "${X_NAV_OUTPUT:-$X_NAV_SOURCE/analysis}" --dpi "${DPI:-600}")
        if [[ "$X_NAV_STAGE" == "front_refinement" ]]; then
            extension_args+=(--profile "$PROFILE" --results-root "$RESULTS_DIR")
        fi
        (cd "$SCRIPT_DIR" && "$PY" -m "rstlib.analysis.navigation_${X_NAV_STAGE}" "${extension_args[@]}")
    elif [[ "$X_NAV_STAGE" == "pareto" ]]; then
        local pareto_args=(--profile "$PROFILE" --results-root "$RESULTS_DIR"
            --phase "${X_NAV_PARETO_PHASE:-development}" --dpi "${DPI:-600}")
        [[ -n "${X_NAV_PARETO_REPLICATES:-}" ]] && pareto_args+=(--replicates "$X_NAV_PARETO_REPLICATES")
        [[ "${X_NAV_PARETO_EXPORT:-0}" == "1" ]] && pareto_args+=(--export-manuscript)
        (cd "$SCRIPT_DIR" && "$PY" -m rstlib.analysis.plot_navigation_front "${pareto_args[@]}")
    else
        plot_one exp2 rnn
    fi
}

RUN_LABEL="$COMMAND"
[[ "$COMMAND" == "exp0" ]] && RUN_LABEL="exp1_decoupling"
[[ "$COMMAND" == "exp1" ]] && RUN_LABEL="exp2_acquisition_maintenance"
[[ "$COMMAND" == "exp2" ]] && RUN_LABEL="exp3_navigation_${X_NAV_STAGE}"
[[ "$COMMAND" == "exp2" && "$X_NAV_STAGE" == "pareto" ]] && RUN_LABEL="exp3_pareto_front_${X_NAV_PARETO_PHASE:-development}"
if [[ "$X_DATASET" != "synthetic" ]]; then
    RUN_LABEL="${RUN_LABEL}_$X_DATASET"
fi
[[ "$X_SPECTRAL_REGIME" == "1" ]] && RUN_LABEL="${RUN_LABEL}_spectral_regime"
LOG="$RESULTS_DIR/plot_${RUN_LABEL}_${PROFILE}.log"
[[ "${X_ELECTRICITY_PREFLIGHT:-0}" == "1" ]] && LOG="$RESULTS_DIR/plot_${RUN_LABEL}_preflight.log"
mkdir -p "$RESULTS_DIR"
: >> "$LOG"
export PYTHONUNBUFFERED=1
echo "  log: $LOG"

run_plot_logged() (
    trap 'status=$?; printf "[exit] status=%s time=%s\n" "$status" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"; exit "$status"' EXIT
    echo "[start] time=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "plot_all | command=$COMMAND profile=$PROFILE results=$RESULTS_DIR"
    if [[ "$X_SPECTRAL_REGIME" == "1" ]]; then
        plot_spectral_regime
    else
        case "$COMMAND" in
            exp0) plot_exp0 ;;
            exp1) plot_exp1 ;;
            exp2) plot_exp2 ;;
            all)
                plot_exp0
                plot_exp1
                [[ "$X_DATASET" == "electricity" ]] || plot_exp2
                ;;
        esac
    fi
    echo "[done] $COMMAND/$PROFILE"
)

run_plot_logged 2>&1 | tee -a "$LOG"
