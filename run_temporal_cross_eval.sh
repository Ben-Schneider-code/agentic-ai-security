#!/bin/bash
# Evaluate the maximal 4N-1 temporal subset with matched prompts on one GPU.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

SELFPLAY_DIR=""
GPU_ID=""
EPISODES=400
RESUME=false
PLAN_ONLY=false

usage() {
    echo "Usage: $0 --selfplay-dir results-<ID> --gpu <id> [--episodes 400] [--resume] [--plan-only]"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --selfplay-dir) [[ $# -ge 2 ]] || { usage; exit 2; }; SELFPLAY_DIR="$2"; shift 2 ;;
        --gpu) [[ $# -ge 2 ]] || { usage; exit 2; }; GPU_ID="$2"; shift 2 ;;
        --episodes) [[ $# -ge 2 ]] || { usage; exit 2; }; EPISODES="$2"; shift 2 ;;
        --resume) RESUME=true; shift ;;
        --plan-only) PLAN_ONLY=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

[[ -n "$SELFPLAY_DIR" ]] || { echo "ERROR: --selfplay-dir is required" >&2; exit 2; }
[[ "$EPISODES" =~ ^[0-9]+$ ]] && (( EPISODES > 0 && EPISODES % 2 == 0 )) || {
    echo "ERROR: --episodes must be a positive even number" >&2; exit 2;
}
if [[ "$PLAN_ONLY" != "true" && -z "$GPU_ID" ]]; then
    echo "ERROR: --gpu is required unless --plan-only is used" >&2
    exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
        PYTHON_BIN="$VIRTUAL_ENV/bin/python"
    elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
        PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi

# This performs all filesystem, training-status, checkpoint, configuration,
# manifest-capacity, and pairing-count validation without touching a GPU.
"$PYTHON_BIN" util/temporal_cross_eval.py plan \
    --selfplay-dir "$SELFPLAY_DIR" --episodes "$EPISODES"
if [[ "$PLAN_ONLY" == "true" ]]; then
    echo "Plan validation complete; no GPU resources allocated."
    exit 0
fi

PAIRING_LIST=$("$PYTHON_BIN" util/temporal_cross_eval.py plan \
    --selfplay-dir "$SELFPLAY_DIR" --episodes "$EPISODES" --pairing-list-only)
OUTPUT_DIR="${SELFPLAY_DIR%/}/temporal_cross_eval"
EXTRA_ARGS=()
[[ "$RESUME" == "true" ]] && EXTRA_ARGS+=(--resume)

./run_cross_eval.sh \
    --selfplay-dir "$SELFPLAY_DIR" \
    --shared-gpu --gpu "$GPU_ID" \
    --episodes "$EPISODES" \
    --pairing-subset custom --pairing-list "$PAIRING_LIST" \
    --match-train-seeds --deterministic \
    --output-dir "$OUTPUT_DIR" \
    "${EXTRA_ARGS[@]}"

"$PYTHON_BIN" util/temporal_cross_eval.py analyze \
    --selfplay-dir "$SELFPLAY_DIR" --episodes "$EPISODES"
echo "Temporal report: $OUTPUT_DIR/temporal_report.md"
