# Shared argument parsing for rst.sh and plot_all.sh (Bash 3.2 compatible).
# Call after defining SCRIPT_DIR, COMMAND, PROFILE, RESULTS_DIR and usage().
pipeline_option_value() {
    local key="$1" value="$2" flag="$3"
    if [[ -n "${!key:-}" && "${!key}" != "$value" ]]; then
        echo "Error: $flag conflicts with $key; use one consistent setting." >&2
        exit 2
    fi
    printf -v "$key" '%s' "$value"
    export "$key"
}

pipeline_options() {
    local mode="$1" option value
    shift
    PIPELINE_NAMED=0
    PIPELINE_PLAN_ONLY=0
    COMMAND="${1:-}"
    [[ "$#" -eq 0 ]] || shift
    PROFILE="${PROFILE:-smoke}"
    if [[ "$#" -gt 0 && "$1" != -* ]]; then
        PROFILE="$1"
        shift
    fi
    case "$COMMAND" in
        decoupling) COMMAND=exp0; PIPELINE_NAMED=1 ;;
        maintenance) COMMAND=exp1; PIPELINE_NAMED=1 ;;
        navigation) COMMAND=exp2; PIPELINE_NAMED=1 ;;
    esac
    while [[ "$#" -gt 0 ]]; do
        option="$1"
        case "$option" in
            --help|-h) usage; exit 0 ;;
            --preflight) pipeline_option_value X_ELECTRICITY_PREFLIGHT 1 "$option"; shift ;;
            --foreground)
                [[ "$mode" == run ]] || { echo 'Error: --foreground applies to rst.sh.' >&2; exit 2; }
                pipeline_option_value FOREGROUND 1 "$option"; shift ;;
            --plan-only|--dry-run)
                [[ "$mode" == run ]] || { echo 'Error: --plan-only applies to rst.sh.' >&2; exit 2; }
                PIPELINE_PLAN_ONLY=1; shift ;;
            --dataset|--device|--data-path|--results-dir|--dpi)
                [[ "$#" -ge 2 && -n "$2" && "$2" != --* ]] || { echo "Error: $option requires a value." >&2; exit 2; }
                value="$2"
                case "$option" in
                    --dataset) pipeline_option_value X_DATASET "$value" "$option" ;;
                    --results-dir)
                        if [[ -n "${PIPELINE_RESULTS_OPTION:-}" && "$PIPELINE_RESULTS_OPTION" != "$value" ]]; then
                            echo 'Error: conflicting --results-dir options.' >&2; exit 2
                        fi
                        RESULTS_DIR="$value"; PIPELINE_RESULTS_OPTION="$value"; export RESULTS_DIR ;;
                    --device|--data-path)
                        [[ "$mode" == run ]] || { echo "Error: $option applies to rst.sh." >&2; exit 2; }
                        if [[ "$option" == --device ]]; then
                            case "$value" in auto|cpu|cuda|mps) ;; *) echo 'Error: invalid device.' >&2; exit 2 ;; esac
                            pipeline_option_value DEVICE "$value" "$option"
                        else
                            pipeline_option_value X_DATA_PATH "$value" "$option"
                        fi ;;
                    --dpi)
                        [[ "$mode" == plot && "$COMMAND" != exp0 && "$COMMAND" != all ]] || { echo 'Error: --dpi applies to maintenance/navigation plotting; decoupling uses its fixed 400/600 dpi renderers.' >&2; exit 2; }
                        case "$value" in 400|600) ;; *) echo 'Error: --dpi must be 400 or 600.' >&2; exit 2 ;; esac
                        pipeline_option_value DPI "$value" "$option" ;;
                esac
                shift 2 ;;
            *) echo "Error: unknown option '$option'." >&2; usage >&2; exit 2 ;;
        esac
    done
    if [[ -n "${X_DATA_PATH:-}" && "${X_DATASET:-synthetic}" != electricity ]]; then
        echo 'Error: --data-path / X_DATA_PATH requires the electricity dataset.' >&2; exit 2
    fi
}
