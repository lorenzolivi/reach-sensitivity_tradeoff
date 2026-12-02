# Shared Bash 3.2 argument parsing for the two root launchers.
# Map paper task names to legacy dispatch IDs and validate flag overrides.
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
            --foreground)
                [[ "$mode" == run ]] || { echo 'Error: --foreground applies to rst.sh.' >&2; exit 2; }
                pipeline_option_value FOREGROUND 1 "$option"; shift ;;
            --plan-only|--dry-run)
                [[ "$mode" == run ]] || { echo 'Error: --plan-only applies to rst.sh.' >&2; exit 2; }
                PIPELINE_PLAN_ONLY=1; shift ;;
            --dataset|--device|--results-dir|--dpi)
                [[ "$#" -ge 2 && -n "$2" && "$2" != --* ]] || { echo "Error: $option requires a value." >&2; exit 2; }
                value="$2"
                case "$option" in
                    --dataset) pipeline_option_value X_DATASET "$value" "$option" ;;
                    --results-dir)
                        if [[ -n "${PIPELINE_RESULTS_OPTION:-}" && "$PIPELINE_RESULTS_OPTION" != "$value" ]]; then
                            echo 'Error: conflicting --results-dir options.' >&2; exit 2
                        fi
                        RESULTS_DIR="$value"; PIPELINE_RESULTS_OPTION="$value"; export RESULTS_DIR ;;
                    --device)
                        [[ "$mode" == run ]] || { echo "Error: $option applies to rst.sh." >&2; exit 2; }
                        case "$value" in auto|cpu|cuda|mps) ;; *) echo 'Error: invalid device.' >&2; exit 2 ;; esac
                        pipeline_option_value DEVICE "$value" "$option" ;;
                    --dpi)
                        [[ "$mode" == plot && "$COMMAND" != exp0 && "$COMMAND" != all ]] || { echo 'Error: --dpi applies to maintenance/navigation plotting; decoupling uses its fixed 400/600 dpi renderers.' >&2; exit 2; }
                        case "$value" in 400|600) ;; *) echo 'Error: --dpi must be 400 or 600.' >&2; exit 2 ;; esac
                        pipeline_option_value DPI "$value" "$option" ;;
                esac
                shift 2 ;;
            *) echo "Error: unknown option '$option'." >&2; usage >&2; exit 2 ;;
        esac
    done
    pipeline_check_dataset "${X_DATASET:-synthetic}"
}

pipeline_check_dataset() {
    local dataset="$1" spec
    if [[ "$dataset" != synthetic ]]; then
        echo 'Error: supported dataset: synthetic.' >&2; exit 2
    fi
    if [[ -n "${X_DATA_PATH:-}" || "${X_ELECTRICITY_PREFLIGHT:-0}" != 0 ]]; then
        echo 'Error: external data and preflight settings are retired.' >&2; exit 2
    fi
    for spec in ${X_RNN_SET:-} ${X_NAV_SET:-}; do
        case "$spec" in
            rnn_arm.data_path=*|rnn_arm.electricity_preflight=*)
                echo 'Error: external data and preflight overrides are retired.' >&2; exit 2 ;;
            rnn_arm.dataset=*|navigation.dataset=*)
                if [[ "${spec#*=}" != "$dataset" ]]; then
                    echo "Error: $spec conflicts with the selected dataset ($dataset)." >&2; exit 2
                fi ;;
        esac
    done
}
