#!/usr/bin/env bash
#
# Analysis / plotting launcher for the Reach--Sensitivity Trade-off (rst) paper.
# Counterpart to rst.sh:
#   rst.sh       -> generate data
#   plot_all.sh  -> run analysis (if any) and render high-resolution figures
#
# Usage:
#   ./plot_all.sh exp1     [smoke|full]
#   ./plot_all.sh exp2     [smoke|full]
#   ./plot_all.sh exp3     [smoke|full]
#   ./plot_all.sh emergent [smoke|full]
#   ./plot_all.sh all      [smoke|full]
#
# Reads results/<exp>_<profile>/<modality>/ written by rst.sh and renders PNGs
# back into the same folders (>=400 dpi; 600 dpi for complex figures). No data is
# regenerated. Set DPI to force a single DPI for all figures.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_DIR="${RESULTS_DIR:-${OUTDIR:-$SCRIPT_DIR/results}}"
PY="${PYTHON:-python}"

export MPLBACKEND="${MPLBACKEND:-Agg}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SCRIPT_DIR/.mplcache}"
mkdir -p "$MPLCONFIGDIR"

COMMAND="${1:-}"
PROFILE="${2:-${PROFILE:-smoke}}"
X_POWER_PILOT="${X_POWER_PILOT:-0}"

case "$X_POWER_PILOT" in
    0|1) ;;
    *) echo "Error: X_POWER_PILOT must be 0 or 1." >&2; exit 2 ;;
esac

usage() {
    cat <<'EOF'
plot_all.sh - plotting / analysis launcher for the Reach--Sensitivity Trade-off

Usage:
    ./plot_all.sh exp1     [smoke|full]   Fisher-only versus RSB command comparison
    ./plot_all.sh exp2     [smoke|full]   reach--Fisher front (theory + controlled-injection rnn)
    ./plot_all.sh exp3     [smoke|full]   endpoint reductions (theory)
    ./plot_all.sh emergent [smoke|full]   free-gate complement figure (rnn)
    ./plot_all.sh all      [smoke|full]   render every available figure
    ./plot_all.sh --help                  show this help

Figures are >=400 dpi (600 dpi for complex figures). Set DPI to force one value.
Set X_POWER_PILOT=1 with 'exp1 full' to render the disjoint power-pilot run.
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

if [[ "$X_POWER_PILOT" == "1" && ( "$COMMAND" != "exp1" || "$PROFILE" != "full" ) ]]; then
    echo "Error: X_POWER_PILOT plotting requires 'exp1 full'." >&2
    exit 2
fi

plot_one() {
    local exp="$1" modality="$2"
    local run_role="standard"
    [[ "$X_POWER_PILOT" == "1" ]] && run_role="power_pilot"
    if [[ -n "${DPI:-}" ]]; then
        "$PY" "$SCRIPT_DIR/plot.py" --experiment "$exp" --modality "$modality" \
            --profile "$PROFILE" --results-root "$RESULTS_DIR" \
            --run-role "$run_role" --dpi "$DPI"
    else
        "$PY" "$SCRIPT_DIR/plot.py" --experiment "$exp" --modality "$modality" \
            --profile "$PROFILE" --results-root "$RESULTS_DIR" \
            --run-role "$run_role"
    fi
}

plot_exp1() {
    plot_one exp1 theory
    plot_one exp1 rnn
}
plot_exp2() { plot_one exp2 theory; plot_one exp2 rnn; }
plot_exp3() { plot_one exp3 theory; }
plot_emergent() { plot_one emergent rnn; }

echo "plot_all | command=$COMMAND profile=$PROFILE results=$RESULTS_DIR"
case "$COMMAND" in
    exp1) plot_exp1 ;;
    exp2) plot_exp2 ;;
    exp3) plot_exp3 ;;
    emergent) plot_emergent ;;
    all) plot_exp1; plot_exp2; plot_exp3; plot_emergent ;;
esac
echo "[done] $COMMAND/$PROFILE"
