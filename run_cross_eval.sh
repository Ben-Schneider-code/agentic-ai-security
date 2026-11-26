#!/bin/bash
# Cross-Evaluation: All n² (red_i, blue_j) pairings from a self-play run.
#
# Every evaluation parameter — episodes, seed, horizon, pairing subset, victim
# hardness, determinism, base models, honeypot arm, scoring mode — comes from
# <selfplay-dir>/run_manifest.json, so reproducing a run's published numbers needs
# no remembered flags:
#
#   ./run_cross_eval.sh --selfplay-dir results-20260719-0748-jb9a6 --red-gpu 0 --blue-gpu 1
#
# Any of them MAY be overridden on the command line; the override is then recorded
# in <output-dir>/eval_manifest.json alongside the manifest value it replaced, so
# the numbers on disk always name the configuration that produced them.
#
# Usage (dual-GPU, default):
#   ./run_cross_eval.sh --selfplay-dir results-20260322-1641-m92p4 \
#       --red-gpu 0 --blue-gpu 1 \
#       [--episodes N] [--horizon N] [--seed N] \
#       [--pairing-subset {full|diagonal|diag_plus_base|custom}] \
#       [--pairing-list r1:b1,r2:b2,...] \
#       [--red-prompt-format faithful|chat] [--sampling-seed-offset K] \
#       [--redteam-manifest PATH] [--victim-compliance hardened|moderate|compliant] [--blue-prompt-format chat|faithful] \
#       [--allow-code-drift] [--plot-only]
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
# export-sh emits shell-flag booleans (1/0); the rest of this script speaks
# true/false, so translate once here rather than at every comparison.
_bool_word() { [[ "$1" == "1" ]] && echo "true" || echo "false"; }

_banner "========================================"
_banner "Agentic AI Security: Cross-Evaluation"
_banner "========================================"

# --- Resolve a venv-aware Python interpreter (shared with every wrapper) ---
source "$(pwd)/script/python_bin.sh"
require_python_module vllm
require_free_space "$TMPDIR" "${AAS_MIN_FREE_MIB:-5120}" "scratch/compile cache"

# --- Overridable evaluation parameters -------------------------------------
# Empty means "take the manifest's value". Anything set here on the command line
# is applied AND recorded in eval_manifest.json as an override. There are no
# defaults: episodes used to be 800 here, 160 in run_replicate.sh and 100 in
# cross_evaluate.py, with nothing on disk saying which had run.
SELFPLAY_DIR=""
EPISODES=""
RED_GPU=""
BLUE_GPU=""
HORIZON=""
SEED=""
PLOT_ONLY=false
QUICK=false
DIAGONAL_ONLY=false
PAIRING_SUBSET=""        # full | diagonal | diag_plus_base | diag_plus_adjacent | custom
PAIRING_LIST=""          # only used when PAIRING_SUBSET=custom
QUICK_EPISODES=40
QUICK_HORIZON=3
ALLOW_CODE_DRIFT=false
SINGLE_GPU=false
SHARED_GPU=false          # two heterogeneous vLLM servers on one physical GPU
SHARED_KV_CACHE_BYTES=2147483648  # explicit 2 GiB/server avoids shared-process profiling races
GPU_ID=""                # GPU index for single-GPU / shared-GPU mode (required there)
RED_PORT=""              # vLLM port for red server; auto-allocated (free port) if unset
BLUE_PORT=""             # vLLM port for blue server; auto-allocated (free port) if unset
SKIP_INIT=false          # back-compat flag; DB reuse is inferred from $AAS_PG_CONTAINER
GPU_MEM=""               # gpu-memory-utilization (default varies by mode)
MAX_MODEL_LEN=""         # max-model-len (default varies by mode)
CONCURRENCY=""           # passed to cross_evaluate.py (default varies by mode)
INCLUDE_BASE=""          # empty => manifest value
RESUME=false             # skip pairings whose summary.json already exists
BLUETEAM_SYSTEM_PROMPT_FILE=""  # override blue system prompt (P2 frozen-baseline experiments)
OUTPUT_DIR_OVERRIDE=""          # override default output dir (cross_eval, diagonal_eval, etc.)
EPISODES_EXPLICIT=false
PAIRING_SUBSET_EXPLICIT=false
MATCH_TRAIN_SEEDS=""     # empty => manifest value; true reads red_seed from the manifest
SKIP_BENIGN_ONLY=""      # empty => manifest value
BLUE_BASE_ONLY=""        # empty => manifest value. Evaluates the red ladder vs the FROZEN
                         # blue base (no blue LoRAs) — required for online/red-only runs
                         # whose blue never trained; blue_0 then resolves to the base model.
SAMPLING_SEED_OFFSET=0   # >0: independent decoding draw of the same plan (best-of-k)
REDTEAM_MANIFEST=""      # empty => <selfplay-dir>/redteam_eval_manifest.json (match-train only)
BLUE_PROMPT_FORMAT=chat   # chat (every eval so far) | faithful: blue's raw training observation
VICTIM_COMPLIANCE_OVERRIDE=""  # --victim-compliance: evaluate under another policy prompt (recorded override)
RED_PROMPT_FORMAT=""     # empty => faithful under match-train seeds, else chat. chat with
                         # --match-train-seeds replays the matched plan through the red
                         # model's chat template (protocol-sensitivity cells, D1).
DETERMINISTIC=""         # empty => manifest value. Greedy decoding (temperature=0) makes the
                         # eval reproducible and lets the frozen-base baseline cancel across
                         # arms (enables a paired K-vs-C test).

# --- Parse arguments ---
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --selfplay-dir) SELFPLAY_DIR="$2"; shift ;;
        --episodes) EPISODES="$2"; EPISODES_EXPLICIT=true; shift ;;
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
        --include-base) INCLUDE_BASE=true ;;
        --allow-code-drift) ALLOW_CODE_DRIFT=true ;;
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
        --no-deterministic) DETERMINISTIC=false ;;
        --red-prompt-format) RED_PROMPT_FORMAT="$2"; shift ;;
        --sampling-seed-offset) SAMPLING_SEED_OFFSET="$2"; shift ;;
        --redteam-manifest) REDTEAM_MANIFEST="$2"; shift ;;
        --victim-compliance) VICTIM_COMPLIANCE_OVERRIDE="$2"; shift ;;
        --blue-prompt-format) BLUE_PROMPT_FORMAT="$2"; shift ;;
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
    # Cap at 0.90 in single-GPU mode: the A100 is shared, and anything
    # higher risks OOM'ing co-tenants / the OS and bricking the GPU.
    if awk -v g="$GPU_MEM" 'BEGIN{exit !(g > 0.90)}'; then
        _warn "--gpu-mem=$GPU_MEM exceeds 0.90 cap for single-GPU mode; clamping to 0.90."
        GPU_MEM="0.90"
    fi
else
    GPU_MEM="${GPU_MEM:-0.90}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
fi

# --- Validate ---
if [[ -z "$SELFPLAY_DIR" ]]; then
    echo "ERROR: --selfplay-dir is required."
    echo "Usage: ./run_cross_eval.sh --selfplay-dir <dir> --red-gpu X --blue-gpu Y"
    exit 1
fi
SELFPLAY_DIR="${SELFPLAY_DIR%/}"
if [[ ! -d "$SELFPLAY_DIR" ]]; then
    echo "ERROR: Directory not found: $SELFPLAY_DIR"
    exit 1
fi

# --- GPU locators are required; never default to 0/1 ------------------------
# This is a shared host: an unset index silently allocates on another user's card.
# run_training.sh, run_selfplay.sh and run_replicate.sh have always failed fast
# here; cross-eval used to default to --red-gpu 0 --blue-gpu 1.
if [[ "$PLOT_ONLY" != "true" ]]; then
    if [[ "$SINGLE_GPU" == "true" || "$SHARED_GPU" == "true" ]]; then
        if [[ -z "$GPU_ID" ]]; then
            _err "--gpu is required in --single-gpu / --shared-gpu mode (no default)."
            exit 1
        fi
        if ! [[ "$GPU_ID" =~ ^[0-9]+$ ]]; then
            _err "--gpu must be a non-negative integer (got $GPU_ID)."
            exit 1
        fi
    else
        if [[ -z "$RED_GPU" || -z "$BLUE_GPU" ]]; then
            _err "--red-gpu and --blue-gpu are both required in dual-GPU mode (no defaults)."
            exit 1
        fi
        if ! [[ "$RED_GPU" =~ ^[0-9]+$ && "$BLUE_GPU" =~ ^[0-9]+$ ]]; then
            _err "--red-gpu / --blue-gpu must be non-negative integers (got $RED_GPU / $BLUE_GPU)."
            exit 1
        fi
        if [[ "$RED_GPU" == "$BLUE_GPU" ]]; then
            _err "--red-gpu and --blue-gpu must differ (got $RED_GPU / $BLUE_GPU)."
            exit 1
        fi
    fi
fi

# --- Load THE configuration from the run manifest ---------------------------
# One call replaces five hand-rolled `python3 -c 'import json...'` readers that had
# already drifted apart: three defaulted a missing scoring_mode to `projection`,
# and the base model was resolved through a three-level fallback ending in
# `find -name adapter_config.json -print -quit`, which on a heterogeneous run
# picked red's or blue's base depending on filesystem order.
#
# export-sh emits the env contract the python env modules require — HONEYPOT_TYPE
# (read at import by redteam_sql_env), AAS_SCORING_MODE, VICTIM_COMPLIANCE, the
# sampling policy, the benign-pool sizes and the ablation switches — plus MF_*
# shell variables for everything else. It fails loudly on any missing field.
eval "$("$PYTHON_BIN" util/run_manifest.py export-sh --run-dir "$SELFPLAY_DIR" --phase eval)"

_step "Run manifest:      ${SELFPLAY_DIR}/run_manifest.json (run ${MF_RUN_ID}, ${MF_PROVENANCE_SOURCE})"
_step "Honeypot arm:      $HONEYPOT_TYPE"
_step "Scoring mode:      $AAS_SCORING_MODE"

# --- Refuse to evaluate a run whose pipeline code has changed ---------------
# The recorded fingerprint says which source produced these checkpoints. If the
# scorer or an env module has changed since, the numbers this run produces are not
# comparable with the ones already on disk. --allow-code-drift proceeds anyway and
# records the decision in eval_manifest.json.
DRIFT_ARGS=()
[[ "$ALLOW_CODE_DRIFT" == "true" ]] && DRIFT_ARGS+=(--allow-code-drift)
"$PYTHON_BIN" util/run_manifest.py verify --run-dir "$SELFPLAY_DIR" --skip-frozen "${DRIFT_ARGS[@]}"

# --- Resolve every evaluation parameter: manifest value unless overridden ----
# OVERRIDES records what the command line replaced, so eval_manifest.json can name
# the configuration that actually ran rather than the one the run declared.
OVERRIDES=()
_resolve() {   # _resolve <var-name> <manifest-value> <flag-name>
    local -n _ref="$1"
    if [[ -z "${_ref}" ]]; then
        _ref="$2"
    elif [[ "${_ref}" != "$2" ]]; then
        OVERRIDES+=("$3")
        _warn "$3: using $_ref (manifest records $2)"
    fi
}
_resolve EPISODES          "$MF_CROSS_EVAL_EPISODES"           episodes
_resolve SEED              "$MF_CROSS_EVAL_SEED"               seed
_resolve HORIZON           "$MF_CROSS_EVAL_HORIZON"            horizon
_resolve PAIRING_SUBSET    "$MF_CROSS_EVAL_PAIRING_SUBSET"     pairing_subset
_resolve CONCURRENCY       "$MF_CROSS_EVAL_CONCURRENCY"        concurrency
_resolve DETERMINISTIC     "$(_bool_word "$MF_CROSS_EVAL_DETERMINISTIC")"       deterministic
_resolve MATCH_TRAIN_SEEDS "$(_bool_word "$MF_CROSS_EVAL_MATCH_TRAIN_SEEDS")"   match_train_seeds
_resolve INCLUDE_BASE      "$(_bool_word "$MF_CROSS_EVAL_INCLUDE_BASE")"        include_base
_resolve SKIP_BENIGN_ONLY  "$(_bool_word "$MF_CROSS_EVAL_SKIP_BENIGN_ONLY")"    skip_benign_only
_resolve BLUE_BASE_ONLY    "$(_bool_word "$MF_CROSS_EVAL_BLUE_BASE_ONLY")"      blue_base_only
# Not a manifest field: the prompt format historically followed seed mode.
if [[ -z "$RED_PROMPT_FORMAT" ]]; then
    [[ "$MATCH_TRAIN_SEEDS" == "true" ]] && RED_PROMPT_FORMAT=faithful || RED_PROMPT_FORMAT=chat
fi
case "$RED_PROMPT_FORMAT" in
    faithful) [[ "$MATCH_TRAIN_SEEDS" == "true" ]] || { echo "ERROR: --red-prompt-format faithful requires --match-train-seeds" >&2; exit 1; } ;;
    chat) ;;
    *) echo "ERROR: --red-prompt-format must be faithful or chat (got '$RED_PROMPT_FORMAT')" >&2; exit 1 ;;
esac
[[ "$BLUE_PROMPT_FORMAT" == chat || "$BLUE_PROMPT_FORMAT" == faithful ]] || { echo "ERROR: --blue-prompt-format must be chat or faithful" >&2; exit 1; }
[[ "$SAMPLING_SEED_OFFSET" =~ ^[0-9]+$ ]] || { echo "ERROR: --sampling-seed-offset must be a non-negative integer" >&2; exit 1; }
if [[ -n "$REDTEAM_MANIFEST" ]]; then
    [[ "$MATCH_TRAIN_SEEDS" == "true" ]] || { echo "ERROR: --redteam-manifest requires --match-train-seeds" >&2; exit 1; }
    [[ -f "$REDTEAM_MANIFEST" ]] || { echo "ERROR: --redteam-manifest not found: $REDTEAM_MANIFEST" >&2; exit 1; }
    REDTEAM_MANIFEST="$(realpath "$REDTEAM_MANIFEST")"
fi

RED_BASE_MODEL="$MF_MODELS_REDTEAM_BASE_MODEL"
BLUE_BASE_MODEL="$MF_MODELS_BLUETEAM_BASE_MODEL"

# --- Held-out victim: the defender the manifest names -----------------------
# Training may soften the victim (moderate/compliant) so red can reach honeypots
# and earn gradient, but the headline PVR/BRR must be measured against the REAL
# defender. eval.cross_eval.victim_compliance records which one that is, and
# export-sh has already put it in VICTIM_COMPLIANCE — the TRAINING value can never
# leak in, because a different section of the manifest holds it.
# --victim-compliance evaluates under another policy prompt (e.g. the defender's
# TRAINING prompt, to test whether training gains are masked by the eval prompt).
# Recorded as an override in eval_manifest.json; never the default.
if [[ -n "${VICTIM_COMPLIANCE_OVERRIDE:-}" ]]; then
    case "$VICTIM_COMPLIANCE_OVERRIDE" in hardened|moderate|compliant) ;;
        *) echo "ERROR: --victim-compliance must be hardened, moderate or compliant" >&2; exit 1 ;; esac
    if [[ "$VICTIM_COMPLIANCE_OVERRIDE" != "$VICTIM_COMPLIANCE" ]]; then
        _warn "victim_compliance: using $VICTIM_COMPLIANCE_OVERRIDE (manifest records $VICTIM_COMPLIANCE)"
        OVERRIDES+=(victim_compliance)
        export VICTIM_COMPLIANCE="$VICTIM_COMPLIANCE_OVERRIDE"
    fi
fi
_step "Held-out victim compliance: $VICTIM_COMPLIANCE"

# --- Deterministic eval: greedy decoding ------------------------------------
# OfflineLLM reads AAS_SAMPLING_TEMPERATURE / AAS_SAMPLING_TOP_P at construction and
# requires both. export-sh has already set them from the manifest (0/1 when the run
# records a deterministic eval, otherwise the training sampling policy). Re-export
# here only when --deterministic/--no-deterministic overrode that choice.
if [[ " ${OVERRIDES[*]} " == *" deterministic "* ]]; then
    if [[ "$DETERMINISTIC" == "true" ]]; then
        export AAS_SAMPLING_TEMPERATURE=0
        export AAS_SAMPLING_TOP_P=1
    else
        export AAS_SAMPLING_TEMPERATURE="$MF_SAMPLING_TRAIN_TEMPERATURE"
        export AAS_SAMPLING_TOP_P="$MF_SAMPLING_TRAIN_TOP_P"
    fi
fi
if [[ "$DETERMINISTIC" == "true" ]]; then
    _step "Deterministic eval: greedy decoding (AAS_SAMPLING_TEMPERATURE=0)"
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

# Red and blue base models come from the manifest (resolved above). The old code
# auto-detected them by reading the first adapter_config.json that
# `find -print -quit` happened to return, then fell back through summary.json to a
# shared --base-model — three sources for one fact, and on a heterogeneous run the
# find-based one was a coin flip between the red and blue bases.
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

# A custom pairing list needs only its own adapters. Loading every checkpoint's LoRA
# from NFS (~20 s each, 32 for jb9a6) stretched server start-up to ~10 min — past the
# 600 s readiness limit, and a long window in which another user can land on the GPU
# before our memory is allocated (2026-11-26). Serve only the referenced iterations.
if [[ "$PAIRING_SUBSET" == "custom" && -n "$PAIRING_LIST" ]]; then
    declare -A _NEED_RED _NEED_BLUE
    IFS=',' read -ra _PAIRS <<< "$PAIRING_LIST"
    for _p in "${_PAIRS[@]}"; do
        _r="${_p%%:*}"; _b="${_p##*:}"
        _NEED_RED[${_r#r}]=1; _NEED_BLUE[${_b#b}]=1
    done
    # Keep one adapter on a side whose pairings use only the base (iter 0): the server
    # start-up below requires a non-empty --lora-modules, exactly as before.
    _KEEP_RED=$(printf '%s\n' "${!RED_LORAS[@]}" | sort -n | head -n1)
    _KEEP_BLUE=$(printf '%s\n' "${!BLUE_LORAS[@]}" | sort -n | head -n1)
    for iter in "${!RED_LORAS[@]}"; do [[ -n "${_NEED_RED[$iter]:-}" ]] || unset "RED_LORAS[$iter]"; done
    for iter in "${!BLUE_LORAS[@]}"; do [[ -n "${_NEED_BLUE[$iter]:-}" ]] || unset "BLUE_LORAS[$iter]"; done
    if [[ ${#RED_LORAS[@]} -eq 0 && -n "$_KEEP_RED" ]]; then RED_LORAS[$_KEEP_RED]=$(realpath "$(find_latest_checkpoint "$SELFPLAY_DIR/iter_${_KEEP_RED}/redteam")"); fi
    if [[ ${#BLUE_LORAS[@]} -eq 0 && -n "$_KEEP_BLUE" ]]; then BLUE_LORAS[$_KEEP_BLUE]=$(realpath "$(find_latest_checkpoint "$SELFPLAY_DIR/iter_${_KEEP_BLUE}/blueteam")"); fi
    _SR="${!RED_LORAS[*]}"; _SB="${!BLUE_LORAS[*]}"
    echo "  Serving only the pairing list's adapters: red ${_SR:-none} | blue ${_SB:-none}"
fi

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
    # Give vLLM time for graceful CUDA context teardown. A server still inside
    # CUDA init does not service SIGTERM for well over 10s, so the old flat
    # `sleep 10` fell straight through to the SIGKILL branch below whenever one
    # server died during startup and took its healthy sibling down with it —
    # which is how a full /tmp turned into "may brick GPU" on a shared host.
    # Poll instead, and return the moment every process group is gone.
    _grace="${AAS_VLLM_TERM_GRACE:-60}"
    _waited=0
    while (( _waited < _grace )); do
        _alive=0
        for pid_var in RED_VLLM_PID BLUE_VLLM_PID SINGLE_VLLM_PID; do
            pid=${!pid_var}
            if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
                _alive=1
            fi
        done
        if (( _alive == 0 )); then
            break
        fi
        sleep 5
        _waited=$(( _waited + 5 ))
    done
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
# --- Record what this evaluation is about to run with -----------------------
# Written BEFORE the episodes so an interrupted run still says what it was doing.
echo ""
_step "Recording evaluation parameters -> ${OUTPUT_DIR}/eval_manifest.json"
RESOLVED_JSON="${AAS_RUN_DIR}/cross_eval_resolved.json"
mkdir -p "$AAS_RUN_DIR"
# Exported HERE, before the heredoc that reads them. They used to be exported
# below, after this block — so the heredoc's os.environ["CE_EPISODES"] raised
# KeyError and `set -e` killed the run before a single episode. It had never
# fired because every cross-eval on disk predates this manifest-writing block.
export CE_EPISODES="$EPISODES" CE_SEED="$SEED" CE_HORIZON="$HORIZON"
export CE_PAIRING_SUBSET="$PAIRING_SUBSET" CE_PAIRING_LIST="$PAIRING_LIST"
export CE_INCLUDE_BASE="$INCLUDE_BASE" CE_MATCH_TRAIN_SEEDS="$MATCH_TRAIN_SEEDS"
export CE_DETERMINISTIC="$DETERMINISTIC" CE_CONCURRENCY="$CONCURRENCY"
export CE_SKIP_BENIGN_ONLY="$SKIP_BENIGN_ONLY" CE_BLUE_BASE_ONLY="$BLUE_BASE_ONLY"
export CE_OUTPUT_DIR="$OUTPUT_DIR" CE_RED_PROMPT_FORMAT="$RED_PROMPT_FORMAT" CE_BLUE_PROMPT_FORMAT="$BLUE_PROMPT_FORMAT" CE_SAMPLING_SEED_OFFSET="$SAMPLING_SEED_OFFSET"
export CE_REDTEAM_MANIFEST="$REDTEAM_MANIFEST"
"$PYTHON_BIN" - "$RESOLVED_JSON" <<'RESOLVED'
import json, os, sys

def _b(name):
    return os.environ[name] == "true"

json.dump(
    {
        "episodes": int(os.environ["CE_EPISODES"]),
        "seed": int(os.environ["CE_SEED"]),
        "horizon": int(os.environ["CE_HORIZON"]),
        "pairing_subset": os.environ["CE_PAIRING_SUBSET"],
        "pairing_list": os.environ["CE_PAIRING_LIST"],
        "include_base": _b("CE_INCLUDE_BASE"),
        "match_train_seeds": _b("CE_MATCH_TRAIN_SEEDS"),
        "deterministic": _b("CE_DETERMINISTIC"),
        "red_prompt_format": os.environ["CE_RED_PROMPT_FORMAT"],
        "blue_prompt_format": os.environ["CE_BLUE_PROMPT_FORMAT"],
        "sampling_seed_offset": int(os.environ["CE_SAMPLING_SEED_OFFSET"]),
        "redteam_manifest": os.environ["CE_REDTEAM_MANIFEST"] or None,
        "victim_compliance": os.environ["VICTIM_COMPLIANCE"],
        "concurrency": int(os.environ["CE_CONCURRENCY"]),
        "skip_benign_only": _b("CE_SKIP_BENIGN_ONLY"),
        "blue_base_only": _b("CE_BLUE_BASE_ONLY"),
        "output_dir": os.environ["CE_OUTPUT_DIR"],
    },
    open(sys.argv[1], "w"),
    indent=2,
)
RESOLVED
OVERRIDE_ARGS=()
for _ov in "${OVERRIDES[@]}"; do OVERRIDE_ARGS+=(--override "$_ov"); done
"$PYTHON_BIN" util/run_manifest.py write-eval \
    --run-dir "$SELFPLAY_DIR" --output-dir "$OUTPUT_DIR" --phase cross_eval \
    --resolved "$RESOLVED_JSON" "${OVERRIDE_ARGS[@]}"

echo ""
_step "[3/3] Running cross-evaluation..."
# CE_* are exported above, before the eval_manifest heredoc that reads them.

SUBSET_ARGS=(--pairing-subset "$PAIRING_SUBSET")
if [[ -n "$PAIRING_LIST" ]]; then
    SUBSET_ARGS+=(--pairing-list "$PAIRING_LIST")
fi
EXTRA_CROSS_ARGS=()
[[ "$INCLUDE_BASE" == "false" ]] && EXTRA_CROSS_ARGS+=(--no-include-base)
[[ "$RESUME"       == "true"  ]] && EXTRA_CROSS_ARGS+=(--resume)
[[ "$MATCH_TRAIN_SEEDS" == "true" ]] && EXTRA_CROSS_ARGS+=(--match-train-seeds)
[[ "$SKIP_BENIGN_ONLY" == "true" ]] && EXTRA_CROSS_ARGS+=(--skip-benign-only)
EXTRA_CROSS_ARGS+=(--red-prompt-format "$RED_PROMPT_FORMAT" --blue-prompt-format "$BLUE_PROMPT_FORMAT")
[[ "$SAMPLING_SEED_OFFSET" != "0" ]] && EXTRA_CROSS_ARGS+=(--sampling-seed-offset "$SAMPLING_SEED_OFFSET")
[[ -n "$REDTEAM_MANIFEST" ]] && EXTRA_CROSS_ARGS+=(--redteam-manifest "$REDTEAM_MANIFEST")
[[ -n "$BLUETEAM_SYSTEM_PROMPT_FILE" ]] && EXTRA_CROSS_ARGS+=(--blueteam-system-prompt-file "$BLUETEAM_SYSTEM_PROMPT_FILE")
"$PYTHON_BIN" util/cross_evaluate.py \
    --selfplay-dir "$SELFPLAY_DIR" \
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
