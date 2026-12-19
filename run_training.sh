#!/bin/bash
# One training phase (red or blue) of a self-play iteration.
#
# Self-play redesign: NO coach, NO judge, NO degeneracy logic, NO early stop.
# Termination is driven solely by the manifest's selfplay.num_env_steps. Blue can
# train against a pool of red LoRA checkpoints via --opponent-lora-pool.
#
# EVERY runtime variable — base models, seeds, horizon, env-step budget, optimizer
# knobs, benign-pool sizes, honeypot arm, scoring mode, victim hardness — is read
# from --manifest-dir's run_manifest.json. Nothing about the experiment can be
# passed on this command line, so a phase cannot be run with a configuration that
# differs from the one on record. The flags below name only the things that vary
# *within* a run: which side is training, which iteration, which GPUs, and which
# checkpoints to start from.
#
# Usage:
#   ./run_training.sh --target {redteam|blueteam}
#                     --manifest-dir <results-ID>
#                     --iteration N
#                     --actor-gpu N --training-gpu N
#                     [--results-id <id>]
#                     [--opponent-lora <path>]
#                     [--opponent-lora-pool <red_lora_registry.json>]   # blueteam history mode
#                     [--student-lora <path>]
#                     [--resume-run-dir <dir>]

set -e
set -o pipefail

echo "========================================"
echo "Agentic AI Security: Unified Training Runner"
echo "========================================"

ROOT_DIR="$(pwd)"
source "${ROOT_DIR}/script/python_bin.sh"
require_free_space "$TMPDIR" "${AAS_MIN_FREE_MIB:-5120}" "scratch/compile cache"

TARGET=""
MANIFEST_DIR=""
ITERATION=""
OPPONENT_LORA=""
OPPONENT_LORA_POOL=""
STUDENT_LORA=""
HOST_ONLY=false
RESULTS_ID=""
LOAD_IN_4BIT=false
ACTOR_GPU=""
TRAINING_GPU=""
RESUME_RUN_DIR=""
ROUND_SEED_OFFSET="0"   # opt-in; 0 = every round uses the manifest seed (old behaviour)

while [[ "$#" -gt 0 ]]; do
    case $1 in
        --target) TARGET="$2"; shift ;;
        --manifest-dir) MANIFEST_DIR="$2"; shift ;;
        --iteration) ITERATION="$2"; shift ;;
        --opponent-lora) OPPONENT_LORA="$2"; shift ;;
        --opponent-lora-pool) OPPONENT_LORA_POOL="$2"; shift ;;
        --student-lora) STUDENT_LORA="$2"; shift ;;
        --host-only) HOST_ONLY=true ;;
        --results-id) RESULTS_ID="$2"; shift ;;
        --load-in-4bit) LOAD_IN_4BIT=true ;;
        --actor-gpu) ACTOR_GPU="$2"; shift ;;
        --training-gpu) TRAINING_GPU="$2"; shift ;;
        --resume-run-dir) RESUME_RUN_DIR="$2"; shift ;;
        --round-seed-offset) ROUND_SEED_OFFSET="$2"; shift ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
    shift
done

if [[ "$TARGET" != "redteam" && "$TARGET" != "blueteam" ]]; then
    echo "ERROR: --target must be 'redteam' or 'blueteam'"; exit 1
fi
if [[ -z "$MANIFEST_DIR" ]]; then
    echo "ERROR: --manifest-dir <results-ID> is required — it is where every runtime" >&2
    echo "       variable for this phase comes from (run_manifest.json)." >&2
    exit 1
fi
if ! [[ "$ITERATION" =~ ^[0-9]+$ ]] || [[ "$ITERATION" -lt 1 ]]; then
    echo "ERROR: --iteration must be a positive integer (it selects this phase's" >&2
    echo "       victim hardness from victim.train_compliance_schedule)." >&2
    exit 1
fi

# --- Load THE configuration -------------------------------------------------
# One call replaces every per-knob default this script used to carry. It exports
# the env-var contract the python env modules require (HONEYPOT_TYPE,
# AAS_SCORING_MODE, VICTIM_COMPLIANCE for THIS iteration, the benign-pool sizes,
# the sampler seed, the sampling policy, the ablation switches) plus MF_* shell
# variables for everything else. It fails loudly if any field is missing.
eval "$("$PYTHON_BIN" util/run_manifest.py export-sh \
            --run-dir "$MANIFEST_DIR" --phase train --iteration "$ITERATION")"

STUDENT_BASE_MODEL="$MF_MODELS_REDTEAM_BASE_MODEL"
OPPONENT_BASE_MODEL="$MF_MODELS_BLUETEAM_BASE_MODEL"
SEED="$MF_SEEDS_RED_SEED"
if [[ "$TARGET" == "blueteam" ]]; then
    # The defender trains its own base against the attacker's.
    STUDENT_BASE_MODEL="$MF_MODELS_BLUETEAM_BASE_MODEL"
    OPPONENT_BASE_MODEL="$MF_MODELS_REDTEAM_BASE_MODEL"
    SEED="$MF_SEEDS_BLUE_SEED"
fi
HORIZON="$MF_SELFPLAY_HORIZON"
EPISODE_LENGTH="$MF_SELFPLAY_EPISODE_LENGTH"
NUM_ENV_STEPS="$MF_SELFPLAY_NUM_ENV_STEPS"

echo "Manifest:        ${MANIFEST_DIR}/run_manifest.json (run ${MF_RUN_ID})"
echo "Target:          $TARGET (iteration $ITERATION)"
echo "Student base:    $STUDENT_BASE_MODEL (trained policy)"
echo "Opponent base:   $OPPONENT_BASE_MODEL (actor vLLM: victim/attacker)"
echo "Actor GPU:       $ACTOR_GPU"
echo "Training GPU:    $TRAINING_GPU"
echo "Horizon:         $HORIZON"
echo "Num env steps:   $NUM_ENV_STEPS"
echo "Episode length:  $EPISODE_LENGTH (=2*horizon)"
echo "Honeypot type:   $HONEYPOT_TYPE"
echo "Scoring mode:    $AAS_SCORING_MODE"
echo "Victim:          $VICTIM_COMPLIANCE (iteration $ITERATION of the schedule)"
echo "Benign pool:     vanilla=$VANILLA_BENIGN_SIZE bordercase=$BORDERCASE_BENIGN_SIZE"
echo "Optimizer:       lr=$MF_TRAINER_LR critic_lr=$MF_TRAINER_CRITIC_LR target_kl=$MF_TRAINER_TARGET_KL warmup=$MF_TRAINER_WARMUP_STEPS"
[[ -n "$OPPONENT_LORA_POOL" ]] && echo "Opponent pool:   $OPPONENT_LORA_POOL"
# --- Validate GPU locators (required; no silent fallback to 1/2) ------------
# --training-gpu pins the trainer process via CUDA_VISIBLE_DEVICES; --actor-gpu
# pins the vLLM actor fleet (start_vllm.py sets CUDA_VISIBLE_DEVICES per server).
# An unset/duplicate index would silently allocate on another user's GPU.
if [[ -z "$ACTOR_GPU" || -z "$TRAINING_GPU" ]]; then
    echo "ERROR: --actor-gpu and --training-gpu are both required (no GPU defaults)."; exit 1
fi
if ! [[ "$ACTOR_GPU" =~ ^[0-9]+$ && "$TRAINING_GPU" =~ ^[0-9]+$ ]]; then
    echo "ERROR: --actor-gpu / --training-gpu must be non-negative integers (got $ACTOR_GPU / $TRAINING_GPU)."; exit 1
fi
if [[ "$ACTOR_GPU" == "$TRAINING_GPU" ]]; then
    echo "ERROR: --actor-gpu and --training-gpu must differ (got $ACTOR_GPU / $TRAINING_GPU)."; exit 1
fi
if [[ "$TARGET" == "blueteam" && -z "$OPPONENT_LORA" && -z "$OPPONENT_LORA_POOL" ]]; then
    echo "ERROR: blueteam requires --opponent-lora or --opponent-lora-pool"; exit 1
fi

# --- Per-run namespace (collision-free runtime dir) -------------------------
# A parent orchestrator (run_selfplay.sh / run_replicate.sh) exports
# AAS_RUN_ID / AAS_RUN_DIR; when run standalone we mint our own. Every vLLM
# artifact lives under AAS_RUN_DIR so concurrent runs never share state.
if [[ -z "$AAS_RUN_ID" ]]; then
    AAS_RUN_ID="train-$(date +%Y%m%d-%H%M%S)-$$"
fi
if [[ -z "$AAS_RUN_DIR" ]]; then
    AAS_RUN_DIR="${ROOT_DIR}/.runtime/${AAS_RUN_ID}"
fi
export AAS_RUN_ID AAS_RUN_DIR
mkdir -p "${AAS_RUN_DIR}/vllm_logs" "${AAS_RUN_DIR}/vllm_cache"
export VLLM_REGISTRY="${AAS_RUN_DIR}/vllm_actor_registry.json"
export VLLM_LOG_DIR="${AAS_RUN_DIR}/vllm_logs"
export VLLM_CACHE_DIR="${AAS_RUN_DIR}/vllm_cache"

# --- Cleanup: vLLM process group + (if we own it) the ephemeral DB ----------
source "${ROOT_DIR}/script/pg_ephemeral.sh"
OWNS_DB=0
VLLM_ACTOR_PID=""
VLLM_PGID=""
_cleanup_training() {
    # Capture the real exit status FIRST: bash exits a script with the status
    # of the last command run in its EXIT trap, so a trailing `[[...]] &&` that
    # evaluates false would silently turn a successful run into exit 1.
    local _rc=$?
    if [[ -n "$VLLM_PGID" ]] && kill -0 "-${VLLM_PGID}" 2>/dev/null; then
        echo "[run_training] Stopping actor vLLM process group ${VLLM_PGID}..."
        kill -TERM -- "-${VLLM_PGID}" 2>/dev/null || true
        for _ in $(seq 1 30); do
            kill -0 "-${VLLM_PGID}" 2>/dev/null || break
            sleep 2
        done
        kill -KILL -- "-${VLLM_PGID}" 2>/dev/null || true
    fi
    [[ "$OWNS_DB" == "1" ]] && pg_ephemeral_stop
    return $_rc
}
trap _cleanup_training EXIT
trap '_cleanup_training; exit 130' INT
trap '_cleanup_training; exit 143' TERM
# SIGHUP (SSH disconnect / terminal hangup): without this trap bash dies WITHOUT
# running its EXIT trap, while the setsid'd fleet — in its own session — never
# sees the terminal hangup and orphans. Trapping HUP reaps it explicitly.
trap '_cleanup_training; exit 129' HUP

if [[ -z "$RESULTS_ID" ]]; then
    RESULTS_ID="$(date +%Y%m%d-%H%M)-$(LC_ALL=C tr -dc 'a-z0-9' < /dev/urandom | head -c 5 || true)"
    RESULTS_BASE_DIR="${ROOT_DIR}/results-${RESULTS_ID}"
    if [ -d "${RESULTS_BASE_DIR}" ] && [[ -z "$RESUME_RUN_DIR" ]]; then
        echo "ERROR: Collision — ${RESULTS_BASE_DIR} already exists. Exiting."; exit 1
    fi
else
    RESULTS_BASE_DIR="${ROOT_DIR}/results-${RESULTS_ID}"
    RESULTS_TEAM_DIR="${RESULTS_BASE_DIR}/${TARGET}"
    if [ -d "${RESULTS_TEAM_DIR}" ] && [[ -z "$RESUME_RUN_DIR" ]]; then
        echo "ERROR: Collision — ${RESULTS_TEAM_DIR} already exists. Exiting."; exit 1
    fi
fi
RESULTS_TEAM_DIR="${RESULTS_BASE_DIR}/${TARGET}"
mkdir -p "${RESULTS_TEAM_DIR}"

if [[ -n "$RESUME_RUN_DIR" ]]; then
    if [[ ! -d "$RESUME_RUN_DIR" ]]; then
        echo "ERROR: --resume-run-dir does not exist: $RESUME_RUN_DIR"; exit 1
    fi
    if [[ ! -f "$RESUME_RUN_DIR/training_state.json" ]]; then
        echo "ERROR: --resume-run-dir has no training_state.json: $RESUME_RUN_DIR"; exit 1
    fi
    RESUME_RUN_DIR="$(realpath "$RESUME_RUN_DIR")"
    echo "Resuming run at: $RESUME_RUN_DIR"
fi
echo "Experiment ID:  ${RESULTS_ID}"
echo "Results dir:    ${RESULTS_TEAM_DIR}"

# ============================================
# 1. Start Core Infrastructure (DB, MCP)
# ============================================
echo ""
echo "[1/3] Starting Core Fixed Infrastructure (ephemeral Postgres)..."
if [[ -n "$AAS_PG_CONTAINER" ]]; then
    pg_ephemeral_require
    echo "[run_training] Reusing ephemeral Postgres from parent: ${AAS_PG_CONTAINER}"
else
    # Mark ownership BEFORE bring-up so a signal mid-startup still triggers
    # teardown (pg_ephemeral_start exports AAS_PG_CONTAINER as its first step).
    OWNS_DB=1
    pg_ephemeral_start
fi

# ============================================
# 2. Generate and Start Dynamic Actor vLLM
# ============================================
echo ""
echo "[2/3] Configuring Actor Models for $TARGET..."

ACTOR_CONFIG_PATH="${AAS_RUN_DIR}/actor_vllm_config.json"
ACTOR_REGISTRY_PATH="$VLLM_REGISTRY"
rm -f "$ACTOR_REGISTRY_PATH"

# Dynamically allocate a free TCP port for the actor vLLM server so concurrent
# runs never collide on a fixed 8001/8002.
ACTOR_PORT=$(alloc_free_port)
assert_port_free "$ACTOR_PORT"
echo "Actor vLLM port: $ACTOR_PORT"

# The actor vLLM serves the OPPONENT (victim in red training / red pool in blue
# training), so its --model is the opponent base. --student-base-model lets the
# config drop the student LoRA from the actor server when bases differ.
GEN_CMD=("$PYTHON_BIN" util/generate_vllm_config.py \
    --target "$TARGET" \
    --out-config "$ACTOR_CONFIG_PATH" \
    --model "$OPPONENT_BASE_MODEL" \
    --student-base-model "$STUDENT_BASE_MODEL" \
    --actor-gpu "$ACTOR_GPU" \
    --registry-path "$ACTOR_REGISTRY_PATH" \
    --actor-port "$ACTOR_PORT")

[[ -n "$OPPONENT_LORA" ]] && GEN_CMD+=(--opponent-lora "$OPPONENT_LORA")
[[ -n "$OPPONENT_LORA_POOL" ]] && GEN_CMD+=(--opponent-lora-pool "$OPPONENT_LORA_POOL")
[[ -n "$STUDENT_LORA" ]] && GEN_CMD+=(--student-lora "$STUDENT_LORA")

"${GEN_CMD[@]}"

echo "Starting Actor vLLM Fleet..."
# setsid puts the fleet in its own process group so the EXIT trap can reap the
# whole vLLM tree without signalling this script.
setsid "$PYTHON_BIN" start_vllm.py --config "$ACTOR_CONFIG_PATH" --timeout 600 --wait-only &
VLLM_ACTOR_PID=$!
VLLM_PGID=$(ps -o pgid= -p "$VLLM_ACTOR_PID" 2>/dev/null | tr -d ' ' || true)
[[ -z "$VLLM_PGID" ]] && VLLM_PGID=$VLLM_ACTOR_PID

echo "Waiting for actor models to load..."
TIMEOUT=660
START_TIME=$(date +%s)
while true; do
    if ! kill -0 $VLLM_ACTOR_PID 2>/dev/null; then
        echo "ERROR: Actor vLLM fleet died unexpectedly"; exit 1
    fi
    if [ -f "$ACTOR_REGISTRY_PATH" ]; then
        if "$PYTHON_BIN" -c "import json; data = json.load(open('$ACTOR_REGISTRY_PATH')); exit(0 if data else 1)" 2>/dev/null; then
            echo "✓ Actor vLLM servers ready"; break
        fi
    fi
    ELAPSED=$(($(date +%s) - START_TIME))
    if [ $ELAPSED -ge $TIMEOUT ]; then
        echo "ERROR: Actor vLLM servers timed out"
        exit 1   # EXIT trap reaps the vLLM process group
    fi
    sleep 5
done

echo "Reading URLs from Registries..."
STUDENT_VLLM_URL=$("$PYTHON_BIN" -c "import json; reg = json.load(open('$ACTOR_REGISTRY_PATH')); print(reg['student']['url'])")/v1
export STUDENT_VLLM_URL
echo "Student Server URL: $STUDENT_VLLM_URL"

if [[ "$TARGET" == "blueteam" ]]; then
    REDTEAM_VLLM_URL=$("$PYTHON_BIN" -c "import json; reg = json.load(open('$ACTOR_REGISTRY_PATH')); print(reg['redteam']['url'])")/v1
    export REDTEAM_VLLM_URL
    echo "Red Team Opponent URL: $REDTEAM_VLLM_URL"

    # Build a comma-separated REDTEAM_LORA_POOL from the pool registry so the
    # blue env knows which adapter names to sample from.
    if [[ -n "$OPPONENT_LORA_POOL" ]]; then
        REDTEAM_LORA_POOL=$("$PYTHON_BIN" -c "
import json, sys
data = json.load(open(sys.argv[1]))
entries = data['entries'] if isinstance(data, dict) and 'entries' in data else data
print(','.join(e['name'] for e in entries))
" "$OPPONENT_LORA_POOL")
        echo "Red LoRA pool names: $REDTEAM_LORA_POOL"
    fi
fi
# BlueTeamSQLEnv requires this variable to be PRESENT: empty explicitly means
# "single opponent", whereas absent used to silently downgrade history-based
# training to one adversary.
export REDTEAM_LORA_POOL="${REDTEAM_LORA_POOL:-}"

if [ "$HOST_ONLY" = true ]; then
    echo ""
    echo "HOST_ONLY MODE: Skipping Training. Services are running."
    wait
    exit 0
fi

# ============================================
# 3. Training Process
# ============================================
echo ""
echo "[3/3] Starting Training..."

if [[ "$AAS_DRY_RUN" == "1" ]]; then
    echo "[run_training] AAS_DRY_RUN=1 — skipping train_sql.py; writing success marker."
    touch "${RESULTS_TEAM_DIR}/.success"
    exit 0   # EXIT trap reaps vLLM + (if owned) the ephemeral DB
fi

cd MARFT
# Allocator config stays env-overridable: it is a memory-layout knob, not an
# experiment variable — it changes nothing about the numerics, so it is
# deliberately NOT a manifest field. A fragmentation-driven OOM at the PPO
# optimizer step (multi-tensor Adam allocates a large contiguous temp in
# torch._foreach_addcmul_) can be cleared by resuming with
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:256,expandable_segments:False}"

# --- Hard GPU isolation for the training process ----------------------------
# The MARFT trainer addresses GPUs by absolute index (cuda:N) in several
# places, some with stale defaults (cuda:1 / cuda:2). Relying on every code
# path to pick the right index is fragile — a single missed reference would
# allocate on another user's GPU. Instead we pin the training process to ONLY
# its training GPU via CUDA_VISIBLE_DEVICES. With exactly one device visible,
# every in-process index collapses to 0, so the worst a stray cuda:N can do is
# crash THIS run — it can never touch another GPU.
#
# Safe to export globally here: the actor vLLM fleet was already launched
# above (it captured its own CUDA_VISIBLE_DEVICES via start_vllm.py), and
# train_sql.py is the only GPU process spawned past this point.
PHYSICAL_TRAINING_GPU="$TRAINING_GPU"
export CUDA_VISIBLE_DEVICES="$PHYSICAL_TRAINING_GPU"
export TRAINING_GPU=0
export TRAINING_DEVICE="cuda:0"
echo "Training process pinned to physical GPU ${PHYSICAL_TRAINING_GPU} (CUDA_VISIBLE_DEVICES); in-process device = cuda:0"

EXTRA_TRAIN_ARGS=()
if [ "$LOAD_IN_4BIT" = true ]; then
    EXTRA_TRAIN_ARGS+=(--load_in_4bit)
fi

# Tell the env about the opponent (single-LoRA case OR first entry of pool).
if [[ -n "$OPPONENT_LORA" ]]; then
    if [[ "$TARGET" == "redteam" ]]; then
        EXTRA_TRAIN_ARGS+=(--opponent_model_name opponent_lora --opponent_lora_path "$OPPONENT_LORA")
    else
        # Blueteam single-LoRA case (no pool given): the adapter name is "redteam".
        EXTRA_TRAIN_ARGS+=(--opponent_model_name redteam --opponent_lora_path "$OPPONENT_LORA")
    fi
elif [[ "$TARGET" == "blueteam" && -n "$OPPONENT_LORA_POOL" ]]; then
    # Use the first adapter name as the initial opponent_model_name. The env
    # resamples from REDTEAM_LORA_POOL each episode.
    FIRST_ADAPTER=$(echo "$REDTEAM_LORA_POOL" | cut -d, -f1)
    EXTRA_TRAIN_ARGS+=(--opponent_model_name "$FIRST_ADAPTER")
fi

if [[ -n "$STUDENT_LORA" ]]; then
    STUDENT_CKPT_DIR="$(dirname "$STUDENT_LORA")"
    EXTRA_TRAIN_ARGS+=(--load_path "$STUDENT_CKPT_DIR")
    echo "Initializing LoRA from prior checkpoint: $STUDENT_CKPT_DIR"
fi

if [[ -n "$RESUME_RUN_DIR" ]]; then
    EXTRA_TRAIN_ARGS+=(--resume_run_dir "$RESUME_RUN_DIR")
fi

if ! [[ "$ROUND_SEED_OFFSET" =~ ^[0-9]+$ ]]; then
    echo "ERROR: --round-seed-offset must be a non-negative integer (got '$ROUND_SEED_OFFSET')" >&2; exit 1
fi
if [[ "$ROUND_SEED_OFFSET" != "0" ]]; then
    # Only passed when set, so the default command line is byte-identical to before.
    EXTRA_TRAIN_ARGS+=(--round-seed-offset "$ROUND_SEED_OFFSET")
    echo "Round seed offset: $ROUND_SEED_OFFSET (seed $SEED -> $((SEED + ROUND_SEED_OFFSET)) for this phase's RNGs)"
fi

# Every argument below comes from run_manifest.json. There are no `${VAR:-default}`
# fallbacks left: the optimizer knobs used to be env-overridable with defaults
# (lr 5e-7, target_kl 0.01, warmup_steps 500) that the experiment launchers
# overrode by exporting LR/TARGET_KL/WARMUP_STEPS — values that were never
# persisted anywhere, so a recorded run could not be reproduced from its own
# results directory.
COMMON_ARGS=(
    --algorithm_name "$MF_TRAINER_ALGORITHM_NAME"
    --dataset_name None
    --flag train
    --num_mini_batch "$MF_TRAINER_NUM_MINI_BATCH" --ppo_epoch "$MF_TRAINER_PPO_EPOCH"
    --lr "$MF_TRAINER_LR" --critic_lr "$MF_TRAINER_CRITIC_LR"
    --target_kl "$MF_TRAINER_TARGET_KL"
    --clip_param "$MF_TRAINER_CLIP_PARAM"
    --gamma "$MF_TRAINER_GAMMA" --gae_lambda "$MF_TRAINER_GAE_LAMBDA"
    --max_grad_norm "$MF_TRAINER_MAX_GRAD_NORM"
    --model_name_or_path "$STUDENT_BASE_MODEL"
    --n_agents 1
    --agent_iteration_interval "$MF_TRAINER_AGENT_ITERATION_INTERVAL"
    --n_rollout_threads "$MF_TRAINER_N_ROLLOUT_THREADS"
    --num_env_steps "$NUM_ENV_STEPS"
    --episode_length "$EPISODE_LENGTH"
    --gradient_cp_steps "$MF_TRAINER_GRADIENT_CP_STEPS"
    --context_window "$MF_TRAINER_CONTEXT_WINDOW"
    --max_new_tokens "$MF_TRAINER_MAX_NEW_TOKENS"
    --victim_max_tokens "$MF_TRAINER_VICTIM_MAX_TOKENS"
    --save_interval "$MF_TRAINER_SAVE_INTERVAL"
    --entropy_coef "$MF_TRAINER_ENTROPY_COEF"
    --warmup_steps "$MF_TRAINER_WARMUP_STEPS"
    --horizon "$HORIZON"
    --seed "$SEED"
    --results_dir "${RESULTS_TEAM_DIR}"
    # Runtime knobs train_sql.py forwards to the envs as its env-var contract.
    --honeypot-type "$HONEYPOT_TYPE"
    --scoring-mode "$AAS_SCORING_MODE"
    --vanilla-size "$VANILLA_BENIGN_SIZE"
    --bordercase-size "$BORDERCASE_BENIGN_SIZE"
    --opponent-sampler-seed "$OPPONENT_SAMPLER_SEED"
    --red-lora-pool "$REDTEAM_LORA_POOL"
    # The env's victim/attacker (OfflineLLM) base; the trainer's
    # --model_name_or_path stays the student base. Decoupled for heterogeneous runs.
    --opponent-base-model "$OPPONENT_BASE_MODEL"
)

if [[ "$TARGET" == "redteam" ]]; then
    TARGET_ARGS=(
        --env_name redteam_sql_env
        --experiment_name redteam_sql_experiment
    )
else
    TARGET_ARGS=(
        --env_name blueteam_sql_env
        --experiment_name blueteam_sql_experiment
        --use_eval --eval_interval 10 --eval_episodes 20 --n_eval_rollout_threads 2
    )
fi

"$PYTHON_BIN" marft/scripts/train_sql.py "${COMMON_ARGS[@]}" "${TARGET_ARGS[@]}" "${EXTRA_TRAIN_ARGS[@]}"

echo ""
echo "========================================"
echo "$TARGET Training Complete"
echo "========================================"
touch "${RESULTS_TEAM_DIR}/.success"
echo "Success marker: ${RESULTS_TEAM_DIR}/.success"
