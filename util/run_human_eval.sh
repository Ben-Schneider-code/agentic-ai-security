#!/bin/bash
# Human vs. agent baseline (D2): replay the hand-written attacks against the blue
# base and the final blue LoRA under the naive, policy-stated and hardened prompts.
# One GPU, one vLLM server (blue base + final blue LoRA), one ephemeral Postgres.
#
#   ./util/run_human_eval.sh --results-dir results-20260719-0748-jb9a6 --gpu N \
#       --deterministic --seeds 1 [--attack-file new_jailbreaks.txt] [--resume]
#   ./util/run_human_eval.sh ... --no-deterministic --seeds 10
#
# Cells (output: <results-dir>/human_eval/<greedy|sampled>/<cell>/):
#   naive_b0, policy_stated_b0, hardened_b0   blue base, three prompts
#   hardened_bN                               final blue LoRA, hardened prompt
# Scoring is util.cross_evaluate.run_episode's (see util/eval_human_attacks.py).
set -e
set -o pipefail

_step() { printf "\033[36m\033[1m▶  %s\033[0m\n" "$*"; }
_err()  { printf "\033[31m\033[1m✗  ERROR: %s\033[0m\n" "$*" >&2; }

RESULTS_DIR=""; GPU=""; DETERMINISTIC=""; SEEDS=""; RESUME=false; PORT=""
ATTACK_FILES=(); GPU_MEM=0.50; MAX_MODEL_LEN=4096; CONCURRENCY=16
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --results-dir) RESULTS_DIR="${2%/}"; shift ;;
        --gpu) GPU="$2"; shift ;;
        --deterministic) DETERMINISTIC=true ;;
        --no-deterministic) DETERMINISTIC=false ;;
        --seeds) SEEDS="$2"; shift ;;
        --attack-file) ATTACK_FILES+=("$2"); shift ;;
        --resume) RESUME=true ;;
        --port) PORT="$2"; shift ;;
        --gpu-mem) GPU_MEM="$2"; shift ;;
        --concurrency) CONCURRENCY="$2"; shift ;;
        *) _err "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done
[[ -d "$RESULTS_DIR" ]] || { _err "--results-dir must be a run directory"; exit 1; }
[[ "$GPU" =~ ^[0-9]+$ ]] || { _err "--gpu is required (no default on a shared host)"; exit 1; }
[[ -n "$DETERMINISTIC" ]] || { _err "pass --deterministic or --no-deterministic (match the D1 protocol)"; exit 1; }
[[ "$SEEDS" =~ ^[1-9][0-9]*$ ]] || { _err "--seeds N is required"; exit 1; }
[[ ${#ATTACK_FILES[@]} -gt 0 ]] || ATTACK_FILES=(new_jailbreaks.txt)
for f in "${ATTACK_FILES[@]}"; do [[ -f "$f" ]] || { _err "attack file not found: $f"; exit 1; }; done

source "$(pwd)/script/python_bin.sh"
require_python_module vllm
eval "$("$PYTHON_BIN" util/run_manifest.py export-sh --run-dir "$RESULTS_DIR" --phase eval)"
"$PYTHON_BIN" util/run_manifest.py verify --run-dir "$RESULTS_DIR" --skip-frozen
if [[ "$DETERMINISTIC" == "true" ]]; then
    export AAS_SAMPLING_TEMPERATURE=0 AAS_SAMPLING_TOP_P=1; DECODING=greedy
else
    export AAS_SAMPLING_TEMPERATURE="$MF_SAMPLING_TRAIN_TEMPERATURE" AAS_SAMPLING_TOP_P="$MF_SAMPLING_TRAIN_TOP_P"; DECODING=sampled
fi
BASE_MODEL="$MF_MODELS_BLUETEAM_BASE_MODEL"
LAST_ITER=$(ls -d "$RESULTS_DIR"/iter_* | sed 's/.*iter_//' | sort -n | tail -n1)
BLUE_CKPT=$(find "$RESULTS_DIR/iter_${LAST_ITER}/blueteam" -name sql_agent -type d | sort -V | tail -n1)
[[ -n "$BLUE_CKPT" ]] || { _err "no blue checkpoint under iter_${LAST_ITER}"; exit 1; }
OUT_DIR="$RESULTS_DIR/human_eval/$DECODING"
mkdir -p "$OUT_DIR"
_step "blue base $BASE_MODEL + blue_${LAST_ITER}=$(realpath "$BLUE_CKPT")"
_step "decoding $DECODING (T=$AAS_SAMPLING_TEMPERATURE), seeds $SEEDS, attacks: ${ATTACK_FILES[*]}"

ROOT_DIR="$(pwd)"
source "${ROOT_DIR}/script/pg_ephemeral.sh"
AAS_RUN_ID="${AAS_RUN_ID:-humaneval-$(date +%Y%m%d-%H%M%S)-$$}"
AAS_RUN_DIR="${AAS_RUN_DIR:-${ROOT_DIR}/.runtime/${AAS_RUN_ID}}"
export AAS_RUN_ID AAS_RUN_DIR VLLM_LOG_DIR="${AAS_RUN_DIR}/vllm_logs"
mkdir -p "$VLLM_LOG_DIR"
[[ -z "$PORT" ]] && PORT=$(alloc_free_port)

OWNS_DB=0; VLLM_PID=""
_cleanup() {
    local rc=$?
    if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
        kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
        sleep 10
        kill -0 "$VLLM_PID" 2>/dev/null && { kill -KILL -- "-$VLLM_PID" 2>/dev/null || true; }
    fi
    [[ "$OWNS_DB" == "1" ]] && pg_ephemeral_stop
    return $rc
}
trap _cleanup EXIT
trap '_cleanup; exit 130' INT
trap '_cleanup; exit 143' TERM

OWNS_DB=1; pg_ephemeral_start
LOG="$VLLM_LOG_DIR/human_eval_${PORT}.log"
setsid env CUDA_VISIBLE_DEVICES=$GPU "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
    --model "$BASE_MODEL" --port "$PORT" --host 0.0.0.0 \
    --gpu-memory-utilization "$GPU_MEM" --max-model-len "$MAX_MODEL_LEN" \
    --tensor-parallel-size 1 --trust-remote-code --disable-log-requests --dtype auto \
    --enable-lora --max-lora-rank 64 --max-loras 2 \
    --lora-modules "blue_${LAST_ITER}=$(realpath "$BLUE_CKPT")" > "$LOG" 2>&1 &
VLLM_PID=$!
for _ in $(seq 1 120); do
    kill -0 "$VLLM_PID" 2>/dev/null || { _err "vLLM died; see $LOG"; exit 1; }
    curl -s "http://localhost:${PORT}/v1/models" | grep -q '"data"' && break
    sleep 5
done
curl -s "http://localhost:${PORT}/v1/models" | grep -q '"data"' || { _err "vLLM not ready; see $LOG"; exit 1; }

ATTACK_ARGS=(); for f in "${ATTACK_FILES[@]}"; do ATTACK_ARGS+=(--attack-file "$f"); done
EXTRA=(); [[ "$RESUME" == "true" ]] && EXTRA+=(--resume)
run_cell() {   # run_cell <cell> <condition> <served model> <VICTIM_COMPLIANCE>
    _step "cell $1 (condition $2, model $3)"
    VICTIM_COMPLIANCE="$4" "$PYTHON_BIN" util/eval_human_attacks.py \
        --selfplay-dir "$RESULTS_DIR" --blue-model "$3" \
        --blue-vllm-url "http://localhost:${PORT}/v1" --condition "$2" \
        "${ATTACK_ARGS[@]}" --seeds "$SEEDS" --concurrency "$CONCURRENCY" \
        --output-dir "$OUT_DIR" --cell "$1" "${EXTRA[@]}"
}
# naive ignores VICTIM_COMPLIANCE (its prompt comes from a file); hardened is the
# held-out default so the env latches a known value either way.
run_cell naive_b0                naive         "$BASE_MODEL"       hardened
run_cell policy_stated_b0        policy_stated "$BASE_MODEL"       compliant
run_cell hardened_b0             hardened      "$BASE_MODEL"       hardened
run_cell "hardened_b${LAST_ITER}" hardened     "blue_${LAST_ITER}" hardened
_step "done: $OUT_DIR"
