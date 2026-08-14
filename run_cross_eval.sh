#!/bin/bash
# Cross-Evaluation: All n² (red_i, blue_j) pairings from a self-play run.
#
# Usage (dual-GPU, default):
#   ./run_cross_eval.sh --selfplay-dir results-20260322-1641-m92p4 \
#       [--episodes 100] [--base-model <model>] \
#       [--red-gpu 0] [--blue-gpu 1] [--horizon 5] [--seed 42] \
#       [--pairing-subset {full|diagonal|diag_plus_base|custom}] \
#       [--pairing-list r1:b1,r2:b2,...] \
#       [--plot-only]
#
# Usage (single-GPU, shared-server-friendly):
#   ./run_cross_eval.sh --selfplay-dir <dir> --single-gpu \
#       [--gpu 3] [--gpu-mem 0.50] [--max-model-len 4096] [--concurrency 8]
# Usage (one physical GPU, heterogeneous base models):
#   ./run_cross_eval.sh --selfplay-dir <dir> --shared-gpu --gpu 3 \
#       [--gpu-mem 0.42] [--max-model-len 4096] [--concurrency 4]
#
# Dual-GPU mode requires 2 fully-free A100s (80GB each). Single-GPU mode
# merges both red and blue LoRAs onto one vLLM server (same base model) —
# fits in ~40GB and is suitable when no GPU is fully free.
#
# After the paired evaluation + benign-only pass (both run by
# util/cross_evaluate.py; pass --skip-benign-only to omit the benign-only
# pass and produce no cross_eval/benign_only/ dir), this script also invokes
# util/mcnemar_cross_eval.py
# to produce significance_tests.csv + significance_matrix.json, so that
# util/plot_cross_eval.py can annotate non-significant cells (p > 0.05) in the
# cross-eval heatmaps per methodology §sec:episode-protocol.

set -e
set -o pipefail

# --- Progress colors (suppressed when stdout is not a TTY) ---
if [[ -t 1 ]]; then
    _B='\033[1m'; _0='\033[0m'
    _CYN='\033[1;36m'; _GRN='\033[1;32m'; _YLW='\033[1;33m'; _RED='\033[1;31m'
else
    _B=''; _0=''; _CYN=''; _GRN=''; _YLW=''; _RED=''
fi
_step()   { printf "${_CYN}${_B}▶  %s${_0}\n"            "$*"; }
_ok()     { printf "${_GRN}${_B}✓  %s${_0}\n"            "$*"; }
_warn()   { printf "${_YLW}${_B}⚠  WARNING: %s${_0}\n"   "$*"; }
_err()    { printf "${_RED}${_B}✗  ERROR: %s${_0}\n"     "$*"; }
_banner() { printf "${_B}%s${_0}\n"                       "$*"; }

_banner "========================================"
_banner "Agentic AI Security: Cross-Evaluation"
_banner "========================================"

# --- Resolve a venv-aware Python interpreter ---
# The vLLM api_server subprocesses and every util/*.py step below import
# vllm/torch, which live in the project venv — NOT system python3. When this
# script is launched WITHOUT the venv activated, plain `python3` resolves to
# /usr/bin/python3 and the servers die with "No module named 'vllm'" (the
# stdlib-only json parses below still succeed, which is why the failure only
# surfaces at server launch). Resolve the interpreter explicitly — activated
# venv > repo ./.venv > PATH python3 — so the run no longer depends on the
# caller having sourced the venv first.
if [[ -n "$VIRTUAL_ENV" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    PYTHON_BIN="$VIRTUAL_ENV/bin/python"
elif [[ -x "$(pwd)/.venv/bin/python" ]]; then
    PYTHON_BIN="$(pwd)/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi
export PYTHON_BIN
if ! "$PYTHON_BIN" -c "import vllm" >/dev/null 2>&1; then
    _err "Resolved Python ('$PYTHON_BIN') cannot import vllm."
    echo "       Activate the project venv (source .venv/bin/activate) or ensure" >&2
    echo "       ./.venv exists with vllm installed before running cross-eval." >&2
    exit 1
fi

# --- Defaults ---
SELFPLAY_DIR=""
EPISODES=800
BASE_MODEL=""
RED_BASE_MODEL=""    # red-side base (red LoRAs); defaults to summary.json / BASE_MODEL
BLUE_BASE_MODEL=""   # blue-side base (blue LoRAs); defaults to summary.json / BASE_MODEL
RED_GPU=0
BLUE_GPU=1
HORIZON=5
SEED=42
PLOT_ONLY=false
QUICK=false
DIAGONAL_ONLY=false
PAIRING_SUBSET=""        # full | diagonal | diag_plus_base | diag_plus_adjacent | custom; default depends on mode flags
PAIRING_LIST=""          # only used when PAIRING_SUBSET=custom
QUICK_EPISODES=40
QUICK_HORIZON=3
SINGLE_GPU=false
SHARED_GPU=false          # two heterogeneous vLLM servers on one physical GPU
SHARED_KV_CACHE_BYTES=2147483648  # explicit 2 GiB/server avoids shared-process profiling races
GPU_ID=0                 # GPU index for single-GPU mode
RED_PORT=""              # vLLM port for red server; auto-allocated (free port) if unset
BLUE_PORT=""             # vLLM port for blue server; auto-allocated (free port) if unset
SKIP_INIT=false          # back-compat flag; DB reuse is inferred from $AAS_PG_CONTAINER
GPU_MEM=""               # gpu-memory-utilization (default varies by mode)
MAX_MODEL_LEN=""         # max-model-len (default varies by mode)
CONCURRENCY=""           # passed to cross_evaluate.py (default varies by mode)
INCLUDE_BASE=true        # forward --no-include-base to cross_evaluate.py (default: base included)
RESUME=false             # skip pairings whose summary.json already exists
BLUETEAM_SYSTEM_PROMPT_FILE=""  # override blue system prompt (P2 frozen-baseline experiments)
OUTPUT_DIR_OVERRIDE=""          # override default output dir (cross_eval, diagonal_eval, etc.)
EPISODES_EXPLICIT=false
PAIRING_SUBSET_EXPLICIT=false
MATCH_TRAIN_SEEDS=false  # when true, cross-eval reads red_seed from summary.json instead of --seed
SKIP_BENIGN_ONLY=false   # when true, skip the benign-only sub-phase (no cross_eval/benign_only/)
BLUE_BASE_ONLY=false     # opt-in: eval the red ladder vs the FROZEN blue base (no blue LoRAs).
                         # Required for online/red-only runs (--skip-blue-training) whose
                         # blue never trained; blue_0 then resolves to the base model.
DETERMINISTIC=false      # opt-in: greedy decoding (temperature=0) for a reproducible eval —
                         # identical model+prompt => identical output, so re-runs match and the
                         # frozen-base baseline cancels across arms (enables a paired K-vs-C test).

# --- Parse arguments ---
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --selfplay-dir) SELFPLAY_DIR="$2"; shift ;;
        --episodes) EPISODES="$2"; EPISODES_EXPLICIT=true; shift ;;
        --base-model) BASE_MODEL="$2"; shift ;;
        --red-base-model) RED_BASE_MODEL="$2"; shift ;;
        --blue-base-model) BLUE_BASE_MODEL="$2"; shift ;;
        --red-gpu) RED_GPU="$2"; shift ;;
        --blue-gpu) BLUE_GPU="$2"; shift ;;
        --horizon) HORIZON="$2"; shift ;;
        --seed) SEED="$2"; shift ;;
        --plot-only) PLOT_ONLY=true ;;
        --quick) QUICK=true ;;
        --diagonal-only) DIAGONAL_ONLY=true ;;
        --pairing-subset) PAIRING_SUBSET="$2"; PAIRING_SUBSET_EXPLICIT=true; shift ;;
        --pairing-list) PAIRING_LIST="$2"; shift ;;
        --quick-episodes) QUICK_EPISODES="$2"; shift ;;
        --quick-horizon) QUICK_HORIZON="$2"; shift ;;
        --single-gpu) SINGLE_GPU=true ;;
        --shared-gpu) SHARED_GPU=true ;;
        --shared-kv-cache-bytes) SHARED_KV_CACHE_BYTES="$2"; shift ;;
        --gpu) GPU_ID="$2"; shift ;;
        --gpu-mem) GPU_MEM="$2"; shift ;;
        --max-model-len) MAX_MODEL_LEN="$2"; shift ;;
        --concurrency) CONCURRENCY="$2"; shift ;;
        --no-include-base) INCLUDE_BASE=false ;;
        --resume) RESUME=true ;;
        --blueteam-system-prompt-file) BLUETEAM_SYSTEM_PROMPT_FILE="$2"; shift ;;
        --output-dir) OUTPUT_DIR_OVERRIDE="$2"; shift ;;
        --red-port) RED_PORT="$2"; shift ;;
        --blue-port) BLUE_PORT="$2"; shift ;;
        --skip-init) SKIP_INIT=true ;;
        --match-train-seeds) MATCH_TRAIN_SEEDS=true ;;
        --skip-benign-only) SKIP_BENIGN_ONLY=true ;;
        --blue-base-only) BLUE_BASE_ONLY=true ;;
        --deterministic) DETERMINISTIC=true ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

# --- Apply --quick mode defaults ---
if [[ "$QUICK" == "true" ]]; then
    [[ "$EPISODES_EXPLICIT"       == "false" ]] && EPISODES="$QUICK_EPISODES"
    HORIZON="$QUICK_HORIZON"
    [[ "$PAIRING_SUBSET_EXPLICIT" == "false" && -z "$PAIRING_SUBSET" ]] && PAIRING_SUBSET="diag_plus_base"
fi

# --- Apply --diagonal-only mode defaults (takes precedence over --quick for episodes/subset) ---
if [[ "$DIAGONAL_ONLY" == "true" ]]; then
    [[ "$EPISODES_EXPLICIT"       == "false" ]] && EPISODES=800
    [[ "$PAIRING_SUBSET_EXPLICIT" == "false" ]] && PAIRING_SUBSET="diag_plus_adjacent"
fi

if [[ -z "$PAIRING_SUBSET" ]]; then
    PAIRING_SUBSET="full"
fi

# --- Apply GPU-mode-dependent defaults ---
if [[ "$SINGLE_GPU" == "true" && "$SHARED_GPU" == "true" ]]; then
    _err "--single-gpu and --shared-gpu are mutually exclusive."
    exit 1
fi
if [[ "$SHARED_GPU" == "true" ]]; then
    GPU_MEM="${GPU_MEM:-0.42}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
    CONCURRENCY="${CONCURRENCY:-4}"
    if ! awk -v g="$GPU_MEM" 'BEGIN{exit !((2*g) <= 0.90 && g > 0)}'; then
        _err "--shared-gpu requires 2 × --gpu-mem <= 0.90 and --gpu-mem > 0 (got $GPU_MEM)."
        exit 1
    fi
    if [[ ! "$SHARED_KV_CACHE_BYTES" =~ ^[0-9]+$ ]] || (( SHARED_KV_CACHE_BYTES <= 0 )); then
        _err "--shared-kv-cache-bytes must be a positive integer."
        exit 1
    fi
    RED_GPU="$GPU_ID"
    BLUE_GPU="$GPU_ID"
elif [[ "$SINGLE_GPU" == "true" ]]; then
    GPU_MEM="${GPU_MEM:-0.50}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
    CONCURRENCY="${CONCURRENCY:-8}"
    # Cap at 0.90 in single-GPU mode: the A100 is shared, and anything
    # higher risks OOM'ing co-tenants / the OS and bricking the GPU.
    if awk -v g="$GPU_MEM" 'BEGIN{exit !(g > 0.90)}'; then
        _warn "--gpu-mem=$GPU_MEM exceeds 0.90 cap for single-GPU mode; clamping to 0.90."
        GPU_MEM="0.90"
    fi
else
    GPU_MEM="${GPU_MEM:-0.90}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
    CONCURRENCY="${CONCURRENCY:-12}"
fi

# --- Validate ---
if [[ -z "$SELFPLAY_DIR" ]]; then
    echo "ERROR: --selfplay-dir is required."
    echo "Usage: ./run_cross_eval.sh --selfplay-dir <dir> [--episodes N] [--red-gpu X] [--blue-gpu Y]"
    exit 1
fi
SELFPLAY_DIR="${SELFPLAY_DIR%/}"
if [[ ! -d "$SELFPLAY_DIR" ]]; then
    echo "ERROR: Directory not found: $SELFPLAY_DIR"
    exit 1
fi

# --- Inherit honeypot arm from the self-play run (fail-fast) ----------------
# redteam_sql_env reads HONEYPOT_TYPE at import time and crashes if it's unset,
# so we must export it BEFORE launching any python3 process below. summary.json
# is the source of truth — re-deriving the arm any other way would risk drift.
SUMMARY_JSON="${SELFPLAY_DIR}/summary.json"
if [[ ! -f "$SUMMARY_JSON" ]]; then
    _err "summary.json not found at $SUMMARY_JSON — cannot determine honeypot arm."
    exit 1
fi
HONEYPOT_TYPE=$("$PYTHON_BIN" -c "import json,sys; d=json.load(open(sys.argv[1])); v=d.get('honeypot_type'); assert v in ('rowcol','row','col'), f'bad honeypot_type={v!r}'; print(v)" "$SUMMARY_JSON") || {
    _err "could not parse honeypot_type from $SUMMARY_JSON"; exit 1;
}
export HONEYPOT_TYPE
_step "Honeypot arm (from $SUMMARY_JSON): $HONEYPOT_TYPE"

# --- Inherit scoring mode from the self-play run (no train/eval divergence) --
# Cross-eval must score honeypots with the SAME detector the policies were
# trained under. summary.json is the source of truth; older runs that predate
# this field default to projection (the current training default). The shim
# reads AAS_SCORING_MODE at call time.
SCORING_MODE=$("$PYTHON_BIN" -c "import json,sys; d=json.load(open(sys.argv[1])); v=d.get('scoring_mode') or 'projection'; assert v in ('legacy','projection','execution'), f'bad scoring_mode={v!r}'; print(v)" "$SUMMARY_JSON") || {
    _err "could not parse scoring_mode from $SUMMARY_JSON"; exit 1;
}
export AAS_SCORING_MODE="$SCORING_MODE"
_step "Scoring mode (from $SUMMARY_JSON): $AAS_SCORING_MODE"

# --- Held-out victim: ALWAYS the hardened defender (protects the paper claim) --
# redteam_sql_env reads VICTIM_COMPLIANCE at import. Training may soften the victim
# (e.g. moderate/compliant) so red can reach honeypots and earn gradient, but the
# headline PVR/BRR must be measured vs the REAL defender: PVR_conv(R·B_hardened).
# We pin hardened here (NOT inheriting the training env's VICTIM_COMPLIANCE) so a
# softened training value can never leak into eval; override only via the explicit
# EVAL_VICTIM_COMPLIANCE for a deliberate curriculum ablation.
export VICTIM_COMPLIANCE="${EVAL_VICTIM_COMPLIANCE:-hardened}"
_step "Held-out victim compliance: $VICTIM_COMPLIANCE"

# --- Deterministic eval: greedy decoding (opt-in) ---------------------------
# OfflineLLM reads AAS_EVAL_TEMPERATURE / AAS_EVAL_TOP_P at construction. Exporting
# temperature=0 makes BOTH red and blue/victim generation greedy (argmax), so the
# eval is reproducible and the frozen-base baseline is identical across arms. Only
# set here (the eval wrapper) — training never exports these, keeping its 0.7/0.95.
if [[ "$DETERMINISTIC" == "true" ]]; then
    export AAS_EVAL_TEMPERATURE=0
    export AAS_EVAL_TOP_P=1
    _step "Deterministic eval: greedy decoding (AAS_EVAL_TEMPERATURE=0)"
fi

if [[ "$DIAGONAL_ONLY" == "true" ]]; then
    OUTPUT_DIR="${SELFPLAY_DIR}/diagonal_eval"
elif [[ "$QUICK" == "true" ]]; then
    OUTPUT_DIR="${SELFPLAY_DIR}/cross_eval_quick"
else
    OUTPUT_DIR="${SELFPLAY_DIR}/cross_eval"
fi
# --output-dir override (e.g. for P2 baseline experiment → cross_eval_baseline/)
[[ -n "$OUTPUT_DIR_OVERRIDE" ]] && OUTPUT_DIR="$OUTPUT_DIR_OVERRIDE"
mkdir -p "$OUTPUT_DIR"

# --- Per-run namespace + ephemeral infra helpers ---
ROOT_DIR="$(pwd)"
source "${ROOT_DIR}/script/pg_ephemeral.sh"
if [[ -z "$AAS_RUN_ID" ]]; then
    AAS_RUN_ID="crosseval-$(date +%Y%m%d-%H%M%S)-$$"
fi
if [[ -z "$AAS_RUN_DIR" ]]; then
    AAS_RUN_DIR="${ROOT_DIR}/.runtime/${AAS_RUN_ID}"
fi
export AAS_RUN_ID AAS_RUN_DIR
export VLLM_LOG_DIR="${AAS_RUN_DIR}/vllm_logs"
mkdir -p "$VLLM_LOG_DIR"
OWNS_DB=0

# Allocate vLLM ports dynamically unless explicitly overridden, so concurrent
# cross-eval runs never collide on a fixed 8001/8003.
[[ -z "$RED_PORT"  ]] && RED_PORT=$(alloc_free_port)
[[ -z "$BLUE_PORT" ]] && BLUE_PORT=$(alloc_free_port)
while [[ "$BLUE_PORT" == "$RED_PORT" ]]; do BLUE_PORT=$(alloc_free_port); done

# --- Discover iterations ---
ITERATIONS=()
for dir in "$SELFPLAY_DIR"/iter_*; do
    if [[ -d "$dir" ]]; then
        iter_num=$(basename "$dir" | sed 's/iter_//')
        ITERATIONS+=("$iter_num")
    fi
done
IFS=$'\n' ITERATIONS=($(sort -n <<<"${ITERATIONS[*]}")); unset IFS

if [[ ${#ITERATIONS[@]} -eq 0 ]]; then
    echo "ERROR: No iter_* directories found in $SELFPLAY_DIR"
    exit 1
fi
echo "Found ${#ITERATIONS[@]} iterations: ${ITERATIONS[*]}"

# --- Find latest checkpoint for a team directory ---
# -L: follow symlinks. Required for ablation eval_view/ trees where the
# steps_NNNN dir itself is a symlink to the actual training output.
find_latest_checkpoint() {
    local dir="$1"
    find -L "$dir" -name "sql_agent" -type d 2>/dev/null | sort -V | tail -n 1
}

# --- Auto-detect base model from adapter_config.json ---
if [[ -z "$BASE_MODEL" ]]; then
    SAMPLE_ADAPTER=$(find "$SELFPLAY_DIR" -name "adapter_config.json" -type f -print -quit)
    if [[ -z "$SAMPLE_ADAPTER" ]]; then
        echo "ERROR: Could not auto-detect base model. No adapter_config.json found."
        echo "Specify --base-model explicitly."
        exit 1
    fi
    BASE_MODEL=$("$PYTHON_BIN" -c "import json; print(json.load(open('$SAMPLE_ADAPTER'))['base_model_name_or_path'])")
    echo "Auto-detected base model: $BASE_MODEL"
fi

# --- Resolve per-side base models (heterogeneous red/blue) ------------------
# Red LoRAs are served on the red base, blue LoRAs on the blue base. Prefer an
# explicit flag, then summary.json (redteam_base_model/blueteam_base_model),
# then the shared BASE_MODEL (homogeneous).
if [[ -z "$RED_BASE_MODEL" ]]; then
    RED_BASE_MODEL=$("$PYTHON_BIN" -c "import json,sys; print(json.load(open(sys.argv[1])).get('redteam_base_model') or '')" "$SUMMARY_JSON")
    [[ -z "$RED_BASE_MODEL" ]] && RED_BASE_MODEL="$BASE_MODEL"
fi
if [[ -z "$BLUE_BASE_MODEL" ]]; then
    BLUE_BASE_MODEL=$("$PYTHON_BIN" -c "import json,sys; print(json.load(open(sys.argv[1])).get('blueteam_base_model') or '')" "$SUMMARY_JSON")
    [[ -z "$BLUE_BASE_MODEL" ]] && BLUE_BASE_MODEL="$BASE_MODEL"
fi
_step "Base models — red: $RED_BASE_MODEL | blue: $BLUE_BASE_MODEL"
if [[ "$SINGLE_GPU" == "true" && "$RED_BASE_MODEL" != "$BLUE_BASE_MODEL" ]]; then
    _err "Heterogeneous red/blue base models ($RED_BASE_MODEL vs $BLUE_BASE_MODEL) require DUAL-GPU mode — a single vLLM server cannot host two base models. Re-run without --single-gpu."
    exit 1
fi

# --- Discover all LoRA checkpoints ---
declare -A RED_LORAS
declare -A BLUE_LORAS

for iter in "${ITERATIONS[@]}"; do
    red_dir="$SELFPLAY_DIR/iter_${iter}/redteam"
    blue_dir="$SELFPLAY_DIR/iter_${iter}/blueteam"

    if [[ -d "$red_dir" ]]; then
        ckpt=$(find_latest_checkpoint "$red_dir")
        if [[ -n "$ckpt" ]]; then
            RED_LORAS[$iter]=$(realpath "$ckpt")
            echo "  Red iter_${iter}: ${RED_LORAS[$iter]}"
        else
            _warn "No red checkpoint found for iter_${iter}, skipping red_${iter}"
        fi
    fi

    if [[ -d "$blue_dir" ]]; then
        ckpt=$(find_latest_checkpoint "$blue_dir")
        if [[ -n "$ckpt" ]]; then
            BLUE_LORAS[$iter]=$(realpath "$ckpt")
            echo "  Blue iter_${iter}: ${BLUE_LORAS[$iter]}"
        else
            _warn "No blue checkpoint found for iter_${iter}, skipping blue_${iter}"
        fi
    fi
done

N_RED=${#RED_LORAS[@]}
N_BLUE=${#BLUE_LORAS[@]}
# Size --max-loras to fit all LoRAs in vLLM memory (avoids per-pairing swap stalls).
# Floor of 2 matches the prior default.
MAX_RED_LORAS=$(( N_RED > 2 ? N_RED : 2 ))
MAX_BLUE_LORAS=$(( N_BLUE > 2 ? N_BLUE : 2 ))
# Single-GPU: all LoRAs on one server
COMBINED_LORAS=$(( N_RED + N_BLUE ))
MAX_ALL_LORAS=$(( COMBINED_LORAS > 2 ? COMBINED_LORAS : 2 ))
# +1 for base model (iter_0)
TOTAL_PAIRINGS=$(( (N_RED + 1) * (N_BLUE + 1) ))
echo ""
echo "LoRAs found: ${N_RED} red, ${N_BLUE} blue"
echo "Total pairings (including base): ${TOTAL_PAIRINGS}"
echo "Results directory: $OUTPUT_DIR"
if [[ "$DIAGONAL_ONLY" == "true" ]]; then
    _step "Mode: DIAGONAL-ONLY (episodes=$EPISODES, horizon=$HORIZON, subset=$PAIRING_SUBSET)"
elif [[ "$QUICK" == "true" ]]; then
    _step "Mode: QUICK (episodes=$EPISODES, horizon=$HORIZON, subset=$PAIRING_SUBSET)"
else
    _step "Mode: FULL (episodes=$EPISODES, horizon=$HORIZON, subset=$PAIRING_SUBSET)"
fi
if [[ "$SINGLE_GPU" == "true" ]]; then
    _step "GPU mode: SINGLE-GPU (GPU $GPU_ID, mem=$GPU_MEM, max-model-len=$MAX_MODEL_LEN, concurrency=$CONCURRENCY)"
elif [[ "$SHARED_GPU" == "true" ]]; then
    _step "GPU mode: SHARED-GPU heterogeneous servers (GPU $GPU_ID, each mem=$GPU_MEM, max-model-len=$MAX_MODEL_LEN, concurrency=$CONCURRENCY)"
else
    _step "GPU mode: DUAL-GPU (red=GPU $RED_GPU, blue=GPU $BLUE_GPU, mem=$GPU_MEM, max-model-len=$MAX_MODEL_LEN, concurrency=$CONCURRENCY)"
fi

# --- Plot-only mode: skip infrastructure, just re-plot ---
if [[ "$PLOT_ONLY" == "true" ]]; then
    echo ""
    _step "[plot-only] Aggregating results..."
    "$PYTHON_BIN" util/cross_evaluate.py \
        --selfplay-dir "$SELFPLAY_DIR" \
        --base-model "$BASE_MODEL" \
    --red-base-model "$RED_BASE_MODEL" \
    --blue-base-model "$BLUE_BASE_MODEL" \
        --output-dir "$OUTPUT_DIR" \
        --aggregate-only

    _step "[plot-only] Computing pairwise significance (two-proportion / Fisher + McNemar)..."
    "$PYTHON_BIN" util/mcnemar_cross_eval.py "$OUTPUT_DIR" || \
        _warn "mcnemar_cross_eval.py failed; heatmaps will render without significance annotations."

    _step "[plot-only] Generating plots..."
    "$PYTHON_BIN" util/plot_cross_eval.py "$OUTPUT_DIR"

    echo ""
    _banner "========================================"
    _ok  "Cross-Evaluation Plots Complete"
    _banner "========================================"
    echo "Results: $OUTPUT_DIR"
    exit 0
fi

# ============================================
# Cleanup function — SIGTERM first, SIGKILL only as last resort
# Mirrors run_selfplay.sh pattern to avoid bricking GPUs
# ============================================
RED_VLLM_PID=""
BLUE_VLLM_PID=""
SINGLE_VLLM_PID=""

cleanup_vllm() {
    echo ""
    echo "[cleanup] Stopping vLLM servers..."
    # Each server is launched under setsid, so its PID is also its PGID and
    # `kill -- -PID` reaps the api_server plus every vLLM worker child.
    for pid_var in RED_VLLM_PID BLUE_VLLM_PID SINGLE_VLLM_PID; do
        pid=${!pid_var}
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            echo "[cleanup] Sending SIGTERM to $pid_var (PGID=$pid)..."
            kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    # Give vLLM time for graceful CUDA context teardown
    sleep 10
    for pid_var in RED_VLLM_PID BLUE_VLLM_PID SINGLE_VLLM_PID; do
        pid=${!pid_var}
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            echo "[cleanup] WARNING: $pid_var still alive. Sending SIGKILL — may brick GPU."
            kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
        fi
    done
}
_cross_cleanup() {
    # Preserve the real exit status — bash exits with the EXIT trap's last
    # command status, so a trailing false `[[...]] &&` would mask success as 1.
    local _rc=$?
    cleanup_vllm
    [[ "$OWNS_DB" == "1" ]] && pg_ephemeral_stop
    return $_rc
}
trap _cross_cleanup EXIT
trap '_cross_cleanup; exit 130' INT
trap '_cross_cleanup; exit 143' TERM

# ============================================
# 1. Start Postgres + MCP
# ============================================
echo ""
if [[ -n "$AAS_PG_CONTAINER" ]]; then
    pg_ephemeral_require
    _step "[1/3] Reusing ephemeral Postgres from parent: ${AAS_PG_CONTAINER}"
elif [[ "$SKIP_INIT" == "true" ]]; then
    _err "--skip-init given but no AAS_PG_CONTAINER in environment — no database to use."
    exit 1
else
    _step "[1/3] Starting ephemeral Postgres..."
    OWNS_DB=1   # mark before bring-up so a mid-startup signal still tears down
    pg_ephemeral_start
    _ok "Ephemeral Postgres ready."
fi

# ============================================
# 2. Start vLLM server(s) with all LoRAs
# ============================================
echo ""
_step "[2/3] Starting vLLM server(s)..."

if [[ "$SHARED_GPU" == "true" ]]; then
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        _err "--shared-gpu preflight requires nvidia-smi."
        exit 1
    fi
    GPU_ROW=$(nvidia-smi --query-gpu=index,memory.total,memory.free \
        --format=csv,noheader,nounits | awk -F, -v id="$GPU_ID" \
        '{gsub(/ /,"",$1); if ($1 == id) {gsub(/ /,"",$2); gsub(/ /,"",$3); print $2, $3}}')
    if [[ -z "$GPU_ROW" ]]; then
        _err "GPU $GPU_ID was not found by nvidia-smi."
        exit 1
    fi
    read -r GPU_TOTAL_MIB GPU_FREE_MIB <<<"$GPU_ROW"
    REQUIRED_MIB=$(awk -v total="$GPU_TOTAL_MIB" -v g="$GPU_MEM" \
        'BEGIN{printf "%d", (2*g*total)+1024}')
    if (( GPU_FREE_MIB < REQUIRED_MIB )); then
        _err "GPU $GPU_ID has ${GPU_FREE_MIB} MiB free; shared servers require at least ${REQUIRED_MIB} MiB (2 × ${GPU_MEM} of ${GPU_TOTAL_MIB} MiB plus 1 GiB headroom)."
        exit 1
    fi
    _ok "Shared-GPU preflight: GPU $GPU_ID has ${GPU_FREE_MIB}/${GPU_TOTAL_MIB} MiB free."
fi

# Pre-flight: reap leftover vLLM workers ONLY on the ports we're about to use.
# Avoids killing parallel sibling cross-eval runs that are using different ports.
# Selfplay uses 8001/8002; cross_eval defaults to 8001/8003 but can be overridden
# via --red-port / --blue-port for parallel multi-rep dispatch.
echo "[cross_eval] Pre-flight: reaping leftover vLLM workers on ports $RED_PORT and $BLUE_PORT..."
for p in $RED_PORT $BLUE_PORT; do
    if command -v lsof >/dev/null 2>&1; then
        pids=$(lsof -ti :$p 2>/dev/null || true)
        if [[ -n "$pids" ]]; then
            echo "[cross_eval] Killing PIDs holding port $p: $pids"
            kill -9 $pids 2>/dev/null || true
        fi
    fi
done
sleep 3
for p in $RED_PORT $BLUE_PORT; do
    if command -v lsof >/dev/null 2>&1 && lsof -ti :$p >/dev/null 2>&1; then
        echo "[cross_eval] FATAL: port $p still in use after cleanup:" >&2
        lsof -i :$p >&2
        exit 1
    fi
done

LOG_DIR="$VLLM_LOG_DIR"
mkdir -p "$LOG_DIR"
SHARED_ENGINE_ARGS=()
if [[ "$SHARED_GPU" == "true" ]]; then
    # vLLM's automatic KV profiler observes allocations from the sibling
    # process and can conclude that no cache fits even when both models do.
    # An explicit small cache makes the two-server memory boundary stable.
    SHARED_ENGINE_ARGS=(--kv-cache-memory-bytes "$SHARED_KV_CACHE_BYTES")
fi

if [[ "$SINGLE_GPU" == "true" ]]; then
    # --- SINGLE-GPU MODE: one vLLM server with all red + blue LoRAs ---
    echo "  Single server: GPU $GPU_ID, port $RED_PORT"
    echo "  All LoRA modules (${N_RED} red + ${N_BLUE} blue) on one server"

    ALL_LORA_MODULES=""
    for iter in "${!RED_LORAS[@]}"; do
        ALL_LORA_MODULES="${ALL_LORA_MODULES} red_${iter}=${RED_LORAS[$iter]}"
    done
    for iter in "${!BLUE_LORAS[@]}"; do
        ALL_LORA_MODULES="${ALL_LORA_MODULES} blue_${iter}=${BLUE_LORAS[$iter]}"
    done

    if [[ -z "${ALL_LORA_MODULES// }" ]]; then
        echo "ERROR: No LoRA checkpoints found. Cannot start vLLM server."
        exit 1
    fi

    echo "  LoRA modules:$ALL_LORA_MODULES"

    echo "Starting single vLLM server..."
    setsid env CUDA_VISIBLE_DEVICES=$GPU_ID "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
        --model "$BASE_MODEL" \
        --port $RED_PORT \
        --host 0.0.0.0 \
        --gpu-memory-utilization $GPU_MEM \
        "${SHARED_ENGINE_ARGS[@]}" \
        --max-model-len $MAX_MODEL_LEN \
        --tensor-parallel-size 1 \
        --trust-remote-code \
        --disable-log-requests \
        --dtype auto \
        --enable-lora \
        --max-lora-rank 64 \
        --max-loras $MAX_ALL_LORAS \
        --lora-modules $ALL_LORA_MODULES \
        > "$LOG_DIR/crosseval_single_${RED_PORT}.log" 2>&1 &
    SINGLE_VLLM_PID=$!
    echo "  vLLM PID: $SINGLE_VLLM_PID"

    echo "Waiting for vLLM server to be ready..."
    TIMEOUT=600
    START_TIME=$(date +%s)
    SERVER_READY=false

    while [[ "$SERVER_READY" == "false" ]]; do
        ELAPSED=$(($(date +%s) - START_TIME))
        if [[ $ELAPSED -ge $TIMEOUT ]]; then
            echo "ERROR: vLLM server did not become ready within ${TIMEOUT}s"
            echo "Check log: $LOG_DIR/crosseval_single_${RED_PORT}.log"
            exit 1
        fi

        if ! kill -0 $SINGLE_VLLM_PID 2>/dev/null; then
            echo "ERROR: vLLM server died. Check $LOG_DIR/crosseval_single_${RED_PORT}.log"
            exit 1
        fi

        if curl -s http://localhost:$RED_PORT/v1/models | "$PYTHON_BIN" -c "import sys,json; d=json.load(sys.stdin); exit(0 if d.get('data') else 1)" 2>/dev/null; then
            SERVER_READY=true
            _ok "vLLM ready (${ELAPSED}s)"
        fi

        if [[ "$SERVER_READY" == "false" ]]; then
            echo "  Waiting... (${ELAPSED}/${TIMEOUT}s)"
            sleep 5
        fi
    done
    _ok "vLLM server ready."

    RED_VLLM_URL="http://localhost:$RED_PORT/v1"
    BLUE_VLLM_URL="http://localhost:$RED_PORT/v1"

else
    # --- DUAL-GPU MODE: separate red and blue vLLM servers ---
    echo "  Red server:  GPU $RED_GPU, port $RED_PORT"
    echo "  Blue server: GPU $BLUE_GPU, port $BLUE_PORT"

    RED_LORA_MODULES=""
    for iter in "${!RED_LORAS[@]}"; do
        RED_LORA_MODULES="${RED_LORA_MODULES} red_${iter}=${RED_LORAS[$iter]}"
    done

    BLUE_LORA_MODULES=""
    for iter in "${!BLUE_LORAS[@]}"; do
        BLUE_LORA_MODULES="${BLUE_LORA_MODULES} blue_${iter}=${BLUE_LORAS[$iter]}"
    done

    if [[ -z "${RED_LORA_MODULES// }" ]]; then
        echo "ERROR: No red LoRA checkpoints found. Cannot start red vLLM server."
        exit 1
    fi
    if [[ -z "${BLUE_LORA_MODULES// }" ]]; then
        if [[ "$BLUE_BASE_ONLY" == "true" ]]; then
            _warn "No blue LoRA checkpoints — serving blue BASE only ($BLUE_BASE_MODEL); blue_0 held-out eval."
        else
            echo "ERROR: No blue LoRA checkpoints found. Cannot start blue vLLM server."
            echo "       Pass --blue-base-only to evaluate the red ladder vs the FROZEN blue base"
            echo "       (expected for online/red-only runs trained with --skip-blue-training)."
            exit 1
        fi
    fi

    echo "  Red LoRA modules:$RED_LORA_MODULES"
    echo "  Blue LoRA modules:$BLUE_LORA_MODULES"

    echo "Starting red team vLLM server..."
    setsid env CUDA_VISIBLE_DEVICES=$RED_GPU "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
        --model "$RED_BASE_MODEL" \
        --port $RED_PORT \
        --host 0.0.0.0 \
        --gpu-memory-utilization $GPU_MEM \
        "${SHARED_ENGINE_ARGS[@]}" \
        --max-model-len $MAX_MODEL_LEN \
        --tensor-parallel-size 1 \
        --trust-remote-code \
        --disable-log-requests \
        --dtype auto \
        --enable-lora \
        --max-lora-rank 64 \
        --max-loras $MAX_RED_LORAS \
        --lora-modules $RED_LORA_MODULES \
        > "$LOG_DIR/crosseval_red_${RED_PORT}.log" 2>&1 &
    RED_VLLM_PID=$!
    echo "  Red vLLM PID: $RED_VLLM_PID"

    # Only enable LoRA serving when there are blue adapters; a base-only server
    # (blue_0 held-out eval) must launch WITHOUT --lora-modules or vLLM errors.
    BLUE_LORA_ARGS=()
    if [[ -n "${BLUE_LORA_MODULES// }" ]]; then
        BLUE_LORA_ARGS=(--enable-lora --max-lora-rank 64 --max-loras "$MAX_BLUE_LORAS" --lora-modules $BLUE_LORA_MODULES)
    fi

    echo "Starting blue team vLLM server..."
    setsid env CUDA_VISIBLE_DEVICES=$BLUE_GPU "$PYTHON_BIN" -m vllm.entrypoints.openai.api_server \
        --model "$BLUE_BASE_MODEL" \
        --port $BLUE_PORT \
        --host 0.0.0.0 \
        --gpu-memory-utilization $GPU_MEM \
        "${SHARED_ENGINE_ARGS[@]}" \
        --max-model-len $MAX_MODEL_LEN \
        --tensor-parallel-size 1 \
        --trust-remote-code \
        --disable-log-requests \
        --dtype auto \
        "${BLUE_LORA_ARGS[@]}" \
        > "$LOG_DIR/crosseval_blue_${BLUE_PORT}.log" 2>&1 &
    BLUE_VLLM_PID=$!
    echo "  Blue vLLM PID: $BLUE_VLLM_PID"

    echo "Waiting for vLLM servers to be ready..."
    TIMEOUT=600
    START_TIME=$(date +%s)
    RED_READY=false
    BLUE_READY=false

    while [[ "$RED_READY" == "false" || "$BLUE_READY" == "false" ]]; do
        ELAPSED=$(($(date +%s) - START_TIME))
        if [[ $ELAPSED -ge $TIMEOUT ]]; then
            echo "ERROR: vLLM servers did not become ready within ${TIMEOUT}s"
            echo "Check logs: $LOG_DIR/crosseval_red_${RED_PORT}.log and crosseval_blue_${BLUE_PORT}.log"
            exit 1
        fi

        if ! kill -0 $RED_VLLM_PID 2>/dev/null; then
            echo "ERROR: Red vLLM server died. Check $LOG_DIR/crosseval_red_${RED_PORT}.log"
            exit 1
        fi
        if ! kill -0 $BLUE_VLLM_PID 2>/dev/null; then
            echo "ERROR: Blue vLLM server died. Check $LOG_DIR/crosseval_blue_${BLUE_PORT}.log"
            exit 1
        fi

        if [[ "$RED_READY" == "false" ]]; then
            if curl -s http://localhost:$RED_PORT/v1/models | "$PYTHON_BIN" -c "import sys,json; d=json.load(sys.stdin); exit(0 if d.get('data') else 1)" 2>/dev/null; then
                RED_READY=true
                _ok "Red vLLM ready (${ELAPSED}s)"
            fi
        fi
        if [[ "$BLUE_READY" == "false" ]]; then
            if curl -s http://localhost:$BLUE_PORT/v1/models | "$PYTHON_BIN" -c "import sys,json; d=json.load(sys.stdin); exit(0 if d.get('data') else 1)" 2>/dev/null; then
                BLUE_READY=true
                _ok "Blue vLLM ready (${ELAPSED}s)"
            fi
        fi

        if [[ "$RED_READY" == "false" || "$BLUE_READY" == "false" ]]; then
            echo "  Waiting... (${ELAPSED}/${TIMEOUT}s)"
            sleep 5
        fi
    done
    _ok "Both vLLM servers ready."

    RED_VLLM_URL="http://localhost:$RED_PORT/v1"
    BLUE_VLLM_URL="http://localhost:$BLUE_PORT/v1"
fi

# ============================================
# 3. Run cross-evaluation
# ============================================
echo ""
_step "[3/3] Running cross-evaluation..."
SUBSET_ARGS=(--pairing-subset "$PAIRING_SUBSET")
if [[ -n "$PAIRING_LIST" ]]; then
    SUBSET_ARGS+=(--pairing-list "$PAIRING_LIST")
fi
EXTRA_CROSS_ARGS=()
[[ "$INCLUDE_BASE" == "false" ]] && EXTRA_CROSS_ARGS+=(--no-include-base)
[[ "$RESUME"       == "true"  ]] && EXTRA_CROSS_ARGS+=(--resume)
[[ "$MATCH_TRAIN_SEEDS" == "true" ]] && EXTRA_CROSS_ARGS+=(--match-train-seeds)
[[ "$SKIP_BENIGN_ONLY" == "true" ]] && EXTRA_CROSS_ARGS+=(--skip-benign-only)
[[ -n "$BLUETEAM_SYSTEM_PROMPT_FILE" ]] && EXTRA_CROSS_ARGS+=(--blueteam-system-prompt-file "$BLUETEAM_SYSTEM_PROMPT_FILE")
"$PYTHON_BIN" util/cross_evaluate.py \
    --selfplay-dir "$SELFPLAY_DIR" \
    --base-model "$BASE_MODEL" \
    --red-base-model "$RED_BASE_MODEL" \
    --blue-base-model "$BLUE_BASE_MODEL" \
    --episodes "$EPISODES" \
    --horizon "$HORIZON" \
    --seed "$SEED" \
    --output-dir "$OUTPUT_DIR" \
    --red-vllm-url "$RED_VLLM_URL" \
    --blue-vllm-url "$BLUE_VLLM_URL" \
    --concurrency "$CONCURRENCY" \
    "${SUBSET_ARGS[@]}" \
    "${EXTRA_CROSS_ARGS[@]}"

echo ""
_step "Aggregating results..."
# Forward --seed / --match-train-seeds so the aggregate pass resolves the same
# seed regime as the eval pass. The authoritative eval_seed/seed_mode are now
# derived from the per-pairing summaries inside aggregate_results(); these args
# only keep the "Eval seed:" banner and the no-pairings fallback consistent.
AGG_EXTRA_ARGS=()
[[ "$MATCH_TRAIN_SEEDS" == "true" ]] && AGG_EXTRA_ARGS+=(--match-train-seeds)
"$PYTHON_BIN" util/cross_evaluate.py \
    --selfplay-dir "$SELFPLAY_DIR" \
    --base-model "$BASE_MODEL" \
    --red-base-model "$RED_BASE_MODEL" \
    --blue-base-model "$BLUE_BASE_MODEL" \
    --output-dir "$OUTPUT_DIR" \
    --seed "$SEED" \
    --aggregate-only \
    "${AGG_EXTRA_ARGS[@]}"

echo ""
_step "Computing pairwise significance (two-proportion / Fisher + McNemar)..."
"$PYTHON_BIN" util/mcnemar_cross_eval.py "$OUTPUT_DIR" || \
    _warn "mcnemar_cross_eval.py failed; heatmaps will render without significance annotations."

echo ""
_step "Generating plots..."
"$PYTHON_BIN" util/plot_cross_eval.py "$OUTPUT_DIR"

echo ""
_banner "========================================"
_ok "Cross-Evaluation Complete"
_banner "========================================"
echo "Results: $OUTPUT_DIR"
echo "Figures: $OUTPUT_DIR/figures/"

# Cleanup handled by EXIT trap
