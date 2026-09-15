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
INCLUDE_FRONTIER=false
GPU_MEM=""            # empty => run_cross_eval.sh's shared-GPU default (0.42)
MAX_MODEL_LEN=""      # empty => run_cross_eval.sh's shared-GPU default (4096)
CONCURRENCY=""        # empty => the run manifest's cross_eval.concurrency

usage() {
    echo "Usage: $0 --selfplay-dir results-<ID> --gpu <id> [--episodes 400]"
    echo "          [--include-frontier] [--resume] [--plan-only]"
    echo "          [--gpu-mem F] [--max-model-len N] [--concurrency N]"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --selfplay-dir) [[ $# -ge 2 ]] || { usage; exit 2; }; SELFPLAY_DIR="$2"; shift 2 ;;
        --gpu) [[ $# -ge 2 ]] || { usage; exit 2; }; GPU_ID="$2"; shift 2 ;;
        --episodes) [[ $# -ge 2 ]] || { usage; exit 2; }; EPISODES="$2"; shift 2 ;;
        --gpu-mem) [[ $# -ge 2 ]] || { usage; exit 2; }; GPU_MEM="$2"; shift 2 ;;
        --max-model-len) [[ $# -ge 2 ]] || { usage; exit 2; }; MAX_MODEL_LEN="$2"; shift 2 ;;
        --concurrency) [[ $# -ge 2 ]] || { usage; exit 2; }; CONCURRENCY="$2"; shift 2 ;;
        --include-frontier) INCLUDE_FRONTIER=true; shift ;;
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

source "$ROOT_DIR/script/python_bin.sh"

# The temporal design deliberately departs from the run's recorded cross-eval
# parameters: a custom pairing list, matched training seeds and greedy decoding.
# run_cross_eval.sh records each of those in temporal_cross_eval/eval_manifest.json
# as an override, so the contrast tables always name the settings that produced them.

# --include-frontier adds the 2N+1 cells plot_frontier_tables.py needs (row B_N
# and column R_N). It reaches `plan` ONLY: the extra cells are evaluated, but
# discover()/analyze() keep testing exactly the 4N-1 temporal subset, so the
# contrast tables mean the same thing either way.
PLAN_ARGS=()
[[ "$INCLUDE_FRONTIER" == "true" ]] && PLAN_ARGS+=(--include-frontier)

# This performs all filesystem, training-status, checkpoint, configuration,
# manifest-capacity, and pairing-count validation without touching a GPU.
"$PYTHON_BIN" util/temporal_cross_eval.py plan \
    --selfplay-dir "$SELFPLAY_DIR" --episodes "$EPISODES" "${PLAN_ARGS[@]}"
if [[ "$PLAN_ONLY" == "true" ]]; then
    echo "Plan validation complete; no GPU resources allocated."
    exit 0
fi

PAIRING_LIST=$("$PYTHON_BIN" util/temporal_cross_eval.py plan \
    --selfplay-dir "$SELFPLAY_DIR" --episodes "$EPISODES" \
    "${PLAN_ARGS[@]}" --pairing-list-only)
OUTPUT_DIR="${SELFPLAY_DIR%/}/temporal_cross_eval"
EXTRA_ARGS=()
[[ "$RESUME" == "true" ]] && EXTRA_ARGS+=(--resume)
# Left unset, each of these keeps run_cross_eval.sh's own default (shared-GPU
# 0.42 / 4096) or the run manifest's value (concurrency). Exposed because a
# 16-iteration run serves 16 LoRAs per vLLM server instead of 8.
[[ -n "$GPU_MEM"       ]] && EXTRA_ARGS+=(--gpu-mem "$GPU_MEM")
[[ -n "$MAX_MODEL_LEN" ]] && EXTRA_ARGS+=(--max-model-len "$MAX_MODEL_LEN")
[[ -n "$CONCURRENCY"   ]] && EXTRA_ARGS+=(--concurrency "$CONCURRENCY")

./run_cross_eval.sh \
    --selfplay-dir "$SELFPLAY_DIR" \
    --shared-gpu --gpu "$GPU_ID" \
    --episodes "$EPISODES" \
    --pairing-subset custom --pairing-list "$PAIRING_LIST" \
    --match-train-seeds --deterministic \
    --skip-benign-only \
    --output-dir "$OUTPUT_DIR" \
    "${EXTRA_ARGS[@]}"

"$PYTHON_BIN" util/temporal_cross_eval.py analyze \
    --selfplay-dir "$SELFPLAY_DIR" --episodes "$EPISODES"
echo "Temporal report: $OUTPUT_DIR/temporal_report.md"
