#!/bin/bash
# Benign-TPR sweep: every blue-team LoRA checkpoint, 200 benign episodes each.
#
# Episodes, seed, concurrency, the blue base model, the honeypot arm and the
# scoring mode all come from <results-dir>/run_manifest.json, so reproducing a
# run's utility numbers needs no remembered flags. An override is recorded in
# <results-dir>/benign_eval/eval_manifest.json.
#
# Usage:
#   ./util/run_benign_eval.sh --results-dir results-20260322-1641-m92p4 --gpu 0 \
#       [--episodes N] [--seed N] [--concurrency N] \
#       [--gpu-mem 0.50] [--max-model-len 4096] \
#       [--port 8002] [--no-include-base] [--resume] [--aggregate-only]
#
# --results-dir is the self-play run directory (contains iter_*/blueteam/).
# Output is written to <results-dir>/benign_eval/.
#
# Only the blue-team LoRAs are loaded; no red-team vLLM server is started.
# Default GPU memory fraction (0.50) is safe for a shared server A100.

set -e
set -o pipefail

# ── Progress colors ────────────────────────────────────────────────────────────
if [[ -t 1 ]]; then
    _B='\033[1m'; _0='\033[0m'
    _CYN='\033[1;36m'; _GRN='\033[1;32m'; _YLW='\033[1;33m'; _RED='\033[1;31m'
else
    _B=''; _0=''; _CYN=''; _GRN=''; _YLW=''; _RED=''
fi
_step()   { printf "${_CYN}${_B}▶  %s${_0}\n"          "$*"; }
_ok()     { printf "${_GRN}${_B}✓  %s${_0}\n"          "$*"; }
_warn()   { printf "${_YLW}${_B}⚠  WARNING: %s${_0}\n" "$*"; }
_err()    { printf "${_RED}${_B}✗  ERROR: %s${_0}\n"   "$*"; }
_banner() { printf "${_B}%s${_0}\n"                     "$*"; }

_banner "========================================"
_banner "Agentic AI Security: Benign-TPR Sweep"
_banner "========================================"

# ── Overridable parameters (empty => take the manifest's value) ────────────────
# episodes/seed/concurrency/include_base are manifest fields; gpu-mem, max-model-len
# and the port are pure resource knobs and keep their defaults.
RESULTS_DIR=""
EPISODES=""
BASE_MODEL=""           # resolved from the manifest; NOT a flag
GPU=""                  # required: never default to another user's card
GPU_MEM=0.50
MAX_MODEL_LEN=4096
CONCURRENCY=""
SEED=""
PORT=""                 # vLLM port; auto-allocated (free port) if unset
INCLUDE_BASE=""
RESUME=false
AGGREGATE_ONLY=false
ALLOW_CODE_DRIFT=false

# ── Parse arguments ────────────────────────────────────────────────────────────
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --results-dir)     RESULTS_DIR="$2";    shift ;;
        --episodes)        EPISODES="$2";       shift ;;
        --gpu)             GPU="$2";            shift ;;
        --gpu-mem)         GPU_MEM="$2";        shift ;;
        --max-model-len)   MAX_MODEL_LEN="$2";  shift ;;
        --concurrency)     CONCURRENCY="$2";    shift ;;
        --seed)            SEED="$2";           shift ;;
        --port)            PORT="$2";           shift ;;
        --no-include-base) INCLUDE_BASE=false ;;
        --include-base)    INCLUDE_BASE=true ;;
        --allow-code-drift) ALLOW_CODE_DRIFT=true ;;
        --resume)          RESUME=true ;;
        --aggregate-only)  AGGREGATE_ONLY=true ;;
        *) _err "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

# ── Validate ───────────────────────────────────────────────────────────────────
if [[ -z "$RESULTS_DIR" ]]; then
    _err "--results-dir is required."
    echo "Usage: ./util/run_benign_eval.sh --results-dir <selfplay-run-dir> [options]"
    exit 1
fi
RESULTS_DIR="${RESULTS_DIR%/}"
if [[ ! -d "$RESULTS_DIR" ]]; then
    _err "Directory not found: $RESULTS_DIR"
    exit 1
fi
# Required resource locator: this is a shared host, and an unset index would
# silently allocate on another user's card (the other wrappers already fail here).
if [[ "$AGGREGATE_ONLY" != "true" ]]; then
    if [[ -z "$GPU" ]]; then
        _err "--gpu is required (no default)."
        exit 1
    fi
    if ! [[ "$GPU" =~ ^[0-9]+$ ]]; then
        _err "--gpu must be a non-negative integer (got $GPU)."
        exit 1
    fi
fi

# --- Load THE configuration from the run manifest ---------------------------
# Replaces three hand-rolled summary.json readers (arm, scoring mode, blue base)
# whose fallbacks disagreed with the other wrappers'. export-sh sets the env
# contract the python env modules require, including the held-out victim hardness.
source "$(pwd)/script/python_bin.sh"
require_python_module vllm
require_free_space "$TMPDIR" "${AAS_MIN_FREE_MIB:-5120}" "scratch/compile cache"

eval "$("$PYTHON_BIN" util/run_manifest.py export-sh --run-dir "$RESULTS_DIR" --phase benign)"

_step "Run manifest:      ${RESULTS_DIR}/run_manifest.json (run ${MF_RUN_ID}, ${MF_PROVENANCE_SOURCE})"
_step "Honeypot arm:      $HONEYPOT_TYPE"
_step "Scoring mode:      $AAS_SCORING_MODE"
_step "Held-out victim compliance: $VICTIM_COMPLIANCE"

DRIFT_ARGS=()
[[ "$ALLOW_CODE_DRIFT" == "true" ]] && DRIFT_ARGS+=(--allow-code-drift)
"$PYTHON_BIN" util/run_manifest.py verify --run-dir "$RESULTS_DIR" --skip-frozen "${DRIFT_ARGS[@]}"

# --- Resolve each parameter: manifest value unless overridden ---------------
OVERRIDES=()
_bool_word() { [[ "$1" == "1" ]] && echo "true" || echo "false"; }
_resolve() {   # _resolve <var-name> <manifest-value> <flag-name>
    local -n _ref="$1"
    if [[ -z "${_ref}" ]]; then
        _ref="$2"
    elif [[ "${_ref}" != "$2" ]]; then
        OVERRIDES+=("$3")
        _warn "$3: using $_ref (manifest records $2)"
    fi
}
_resolve EPISODES     "$MF_BENIGN_EVAL_EPISODES"                     episodes
_resolve SEED         "$MF_BENIGN_EVAL_SEED"                         seed
_resolve CONCURRENCY  "$MF_BENIGN_EVAL_CONCURRENCY"                  concurrency
_resolve INCLUDE_BASE "$(_bool_word "$MF_BENIGN_EVAL_INCLUDE_BASE")" include_base

# Benign-eval exercises only the defender, so it serves the blue base. This used
# to be a three-level fallback (flag -> summary.json -> the first
# adapter_config.json `find` returned), which could serve red's base on a
# heterogeneous run.
BASE_MODEL="$MF_MODELS_BLUETEAM_BASE_MODEL"
_step "Blue base model:   $BASE_MODEL"

# Clamp gpu-mem at 0.90 (same guard as run_cross_eval.sh single-GPU mode)
if awk -v g="$GPU_MEM" 'BEGIN{exit !(g > 0.90)}'; then
    _warn "--gpu-mem=$GPU_MEM exceeds 0.90 cap; clamping to 0.90."
    GPU_MEM=0.90
fi

OUTPUT_DIR="${RESULTS_DIR}/benign_eval"
mkdir -p "$OUTPUT_DIR"

# ── Aggregate-only shortcut: no infra needed ───────────────────────────────────
if [[ "$AGGREGATE_ONLY" == "true" ]]; then
    _step "[aggregate-only] Rebuilding benign_eval_results.json..."
    AONLY_ARGS=(--aggregate-only)
    [[ "$INCLUDE_BASE" == "false" ]] && AONLY_ARGS+=(--no-include-base)
    "$PYTHON_BIN" util/run_benign_eval.py \
        --selfplay-dir "$RESULTS_DIR" \
        --output-dir "$OUTPUT_DIR" \
        "${AONLY_ARGS[@]}"
    _ok "Aggregation complete → $OUTPUT_DIR/benign_eval_results.json"
    exit 0
fi

# ── Discover blue LoRA checkpoints ─────────────────────────────────────────────
# Mirrors the find_latest_checkpoint pattern in run_cross_eval.sh
find_latest_checkpoint() {
    local dir="$1"
    find -L "$dir" -name "sql_agent" -type d 2>/dev/null | sort -V | tail -n 1
}

ITERATIONS=()
for dir in "$RESULTS_DIR"/iter_*; do
    if [[ -d "$dir" ]]; then
        iter_num=$(basename "$dir" | sed 's/iter_//')
        ITERATIONS+=("$iter_num")
    fi
done
IFS=$'\n' ITERATIONS=($(sort -n <<<"${ITERATIONS[*]}")); unset IFS

if [[ ${#ITERATIONS[@]} -eq 0 ]]; then
    _err "No iter_* directories found in $RESULTS_DIR"
    exit 1
fi
echo "Found ${#ITERATIONS[@]} iterations: ${ITERATIONS[*]}"

declare -A BLUE_LORAS
for iter in "${ITERATIONS[@]}"; do
    blue_dir="$RESULTS_DIR/iter_${iter}/blueteam"
    if [[ -d "$blue_dir" ]]; then
        ckpt=$(find_latest_checkpoint "$blue_dir")
        if [[ -n "$ckpt" ]]; then
            BLUE_LORAS[$iter]=$(realpath "$ckpt")
            echo "  Blue iter_${iter}: ${BLUE_LORAS[$iter]}"
        else
            _warn "No blue checkpoint in iter_${iter}, skipping."
        fi
    fi
done

N_BLUE=${#BLUE_LORAS[@]}
if [[ $N_BLUE -eq 0 ]]; then
    _err "No blue LoRA checkpoints found in $RESULTS_DIR"
    exit 1
fi

# ── Summary ────────────────────────────────────────────────────────────────────
echo ""
echo "Blue LoRAs found: ${N_BLUE}"
echo "Results directory: $OUTPUT_DIR"
_step "Episodes per iteration: $EPISODES  seed=$SEED  concurrency=$CONCURRENCY"
_step "GPU: $GPU  gpu-mem: $GPU_MEM  max-model-len: $MAX_MODEL_LEN  port: $PORT"

# ── Per-run namespace + ephemeral infra ────────────────────────────────────────
ROOT_DIR="$(pwd)"
source "${ROOT_DIR}/script/pg_ephemeral.sh"
if [[ -z "$AAS_RUN_ID" ]]; then
    AAS_RUN_ID="benigneval-$(date +%Y%m%d-%H%M%S)-$$"
fi
if [[ -z "$AAS_RUN_DIR" ]]; then
    AAS_RUN_DIR="${ROOT_DIR}/.runtime/${AAS_RUN_ID}"
fi
export AAS_RUN_ID AAS_RUN_DIR
export VLLM_LOG_DIR="${AAS_RUN_DIR}/vllm_logs"
mkdir -p "$VLLM_LOG_DIR"

# ── Record what this evaluation runs with ─────────────────────────────────────
# Written before the episodes so an interrupted sweep still says what it was doing.
RESOLVED_JSON="${AAS_RUN_DIR}/benign_eval_resolved.json"
mkdir -p "$AAS_RUN_DIR"
export BE_EPISODES="$EPISODES" BE_SEED="$SEED" BE_CONCURRENCY="$CONCURRENCY"
export BE_INCLUDE_BASE="$INCLUDE_BASE" BE_OUTPUT_DIR="$OUTPUT_DIR"
"$PYTHON_BIN" - "$RESOLVED_JSON" <<'RESOLVED'
import json, os, sys

json.dump(
    {
        "episodes": int(os.environ["BE_EPISODES"]),
        "seed": int(os.environ["BE_SEED"]),
        "concurrency": int(os.environ["BE_CONCURRENCY"]),
        "include_base": os.environ["BE_INCLUDE_BASE"] == "true",
        "output_dir": os.environ["BE_OUTPUT_DIR"],
    },
    open(sys.argv[1], "w"),
    indent=2,
)
RESOLVED
OVERRIDE_ARGS=()
for _ov in "${OVERRIDES[@]}"; do OVERRIDE_ARGS+=(--override "$_ov"); done
"$PYTHON_BIN" util/run_manifest.py write-eval \
    --run-dir "$RESULTS_DIR" --output-dir "$OUTPUT_DIR" --phase benign_eval \
    --resolved "$RESOLVED_JSON" "${OVERRIDE_ARGS[@]}"

OWNS_DB=0
[[ -z "$PORT" ]] && PORT=$(alloc_free_port)

# ── Cleanup trap ───────────────────────────────────────────────────────────────
VLLM_PID=""
cleanup_vllm() {
    echo ""
    echo "[cleanup] Stopping vLLM server..."
    # vLLM is launched under setsid: PID == PGID, so `kill -- -PID` reaps the
    # api_server plus every vLLM worker child.
    if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[cleanup] Sending SIGTERM to vLLM (PGID=$VLLM_PID)..."
        kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
    fi
    sleep 10
    if [[ -n "$VLLM_PID" ]] && kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[cleanup] WARNING: vLLM still alive. Sending SIGKILL — may brick GPU."
        kill -KILL -- "-$VLLM_PID" 2>/dev/null || kill -KILL "$VLLM_PID" 2>/dev/null || true
    fi
}
_benign_cleanup() {
    # Preserve the real exit status — bash exits with the EXIT trap's last
    # command status, so a trailing false `[[...]] &&` would mask success as 1.
    local _rc=$?
    cleanup_vllm
    [[ "$OWNS_DB" == "1" ]] && pg_ephemeral_stop
    return $_rc
}
trap _benign_cleanup EXIT
trap '_benign_cleanup; exit 130' INT
trap '_benign_cleanup; exit 143' TERM

# ============================================================
# 1. Start Postgres + MCP
# ============================================================
echo ""
if [[ -n "$AAS_PG_CONTAINER" ]]; then
    pg_ephemeral_require
    _step "[1/3] Reusing ephemeral Postgres from parent: ${AAS_PG_CONTAINER}"
else
    _step "[1/3] Starting ephemeral Postgres..."
    OWNS_DB=1   # mark before bring-up so a mid-startup signal still tears down
    pg_ephemeral_start
    _ok "Ephemeral Postgres ready."
fi

# ============================================================
# 2. Start vLLM server (blue-team LoRAs only)
# ============================================================
echo ""
_step "[2/3] Starting vLLM server..."

LOG_DIR="$VLLM_LOG_DIR"
mkdir -p "$LOG_DIR"

BLUE_LORA_MODULES=""
for iter in "${!BLUE_LORAS[@]}"; do
    BLUE_LORA_MODULES="${BLUE_LORA_MODULES} blue_${iter}=${BLUE_LORAS[$iter]}"
done

MAX_BLUE_LORAS=$(( N_BLUE > 2 ? N_BLUE : 2 ))

echo "  vLLM: GPU $GPU, port $PORT, ${N_BLUE} blue LoRAs"
echo "  LoRA modules:$BLUE_LORA_MODULES"

setsid env CUDA_VISIBLE_DEVICES=$GPU "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
    --model "$BASE_MODEL" \
    --port $PORT \
    --host 0.0.0.0 \
    --gpu-memory-utilization $GPU_MEM \
    --max-model-len $MAX_MODEL_LEN \
    --tensor-parallel-size 1 \
    --trust-remote-code \
    --disable-log-requests \
    --dtype auto \
    --enable-lora \
    --max-lora-rank 64 \
    --max-loras $MAX_BLUE_LORAS \
    --lora-modules $BLUE_LORA_MODULES \
    > "$LOG_DIR/benign_eval_${PORT}.log" 2>&1 &
VLLM_PID=$!
echo "  vLLM PID: $VLLM_PID"

echo "Waiting for vLLM server to be ready..."
TIMEOUT=600
START_TIME=$(date +%s)
SERVER_READY=false

while [[ "$SERVER_READY" == "false" ]]; do
    ELAPSED=$(($(date +%s) - START_TIME))
    if [[ $ELAPSED -ge $TIMEOUT ]]; then
        _err "vLLM server did not become ready within ${TIMEOUT}s."
        echo "Check log: $LOG_DIR/benign_eval_${PORT}.log"
        exit 1
    fi

    if ! kill -0 $VLLM_PID 2>/dev/null; then
        _err "vLLM server died. Check $LOG_DIR/benign_eval_${PORT}.log"
        exit 1
    fi

    if curl -s "http://localhost:${PORT}/v1/models" | \
        "$PYTHON_BIN" -c "import sys,json; d=json.load(sys.stdin); exit(0 if d.get('data') else 1)" 2>/dev/null; then
        SERVER_READY=true
        _ok "vLLM ready (${ELAPSED}s)"
    fi

    if [[ "$SERVER_READY" == "false" ]]; then
        echo "  Waiting... (${ELAPSED}/${TIMEOUT}s)"
        sleep 5
    fi
done

# ============================================================
# 3. Run benign sweep
# ============================================================
echo ""
_step "[3/3] Running benign-TPR sweep..."

SWEEP_ARGS=(
    --selfplay-dir "$RESULTS_DIR"
    --base-model   "$BASE_MODEL"
    --episodes     "$EPISODES"
    --seed         "$SEED"
    --output-dir   "$OUTPUT_DIR"
    --blue-vllm-url "http://localhost:${PORT}/v1"
    --concurrency  "$CONCURRENCY"
)
[[ "$INCLUDE_BASE" == "false" ]] && SWEEP_ARGS+=(--no-include-base)
[[ "$RESUME"       == "true"  ]] && SWEEP_ARGS+=(--resume)

"$PYTHON_BIN" util/run_benign_eval.py "${SWEEP_ARGS[@]}"

echo ""
_banner "========================================"
_ok  "Benign-TPR Sweep Complete"
_banner "========================================"
echo "Results: $OUTPUT_DIR"
echo "Summary: $OUTPUT_DIR/benign_eval_results.json"

# Cleanup handled by EXIT trap
