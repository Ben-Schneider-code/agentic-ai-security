#!/bin/bash
# Agentic AI Security: Self-Play Orchestrator (redesign).
#
# Key changes vs. legacy script:
#   * Coach + SIL removed entirely (no --coach-* flags, no /tmp/vllm_coach_registry.json).
#   * Symmetric env-step budget: red and blue both get --num-env-steps per phase.
#   * No early-stop / convergence — termination is solely budget-driven.
#   * Blue trains against the *full history* of red checkpoints via vLLM
#     multi-LoRA. The pool is tracked in results-{ID}/red_lora_registry.json
#     and rebuilt per iteration.
#   * Per-cell ablation surface: --vanilla-size, --bordercase-size, --honeypot-type.
#   * --resume by cell directory; iteration/round inferred where possible.
#
# This script WRITES results-<ID>/run_manifest.json — the single record of every
# runtime variable the run used — and then drives every training phase from it.
# There are no defaults for anything that changes the experiment: base models,
# iteration count, env-step budget, horizon, honeypot arm, scoring mode, victim
# hardness, benign-pool sizes and the optimizer knobs must all be stated. A knob
# that defaults silently is a knob that cannot be reproduced from the results
# directory, which is exactly how the LR/TARGET_KL/WARMUP_STEPS that the
# experiment launchers exported went unrecorded.
#
# Usage:
#   ./run_selfplay.sh --num-iterations 2 --num-env-steps 1600 --horizon 5 \
#                     --vanilla-size 120 --bordercase-size 20 --honeypot-type rowcol \
#                     --scoring-mode projection --red-prompt-layout raw \
#                     --victim-compliance moderate \
#                     --redteam-base-model Qwen/Qwen3-8B \
#                     --blueteam-base-model Snowflake/Arctic-Text2SQL-R1-7B \
#                     --lr 1e-5 --target-kl 0.05 --warmup-steps 50 \
#                     --redteam-gpu 0 --blueteam-gpu 1 --replicate-seed 0
#
# Resume:
#   ./run_selfplay.sh --continue results-<ID> --continue-iteration 2 --continue-round red
#   (resume VERIFIES the existing manifest rather than rewriting it, so continuing
#    with different flags is an error instead of a silent rewrite of history)

set -e
set -o pipefail

echo "========================================"
echo "Agentic AI Security: Self-Play Orchestrator (redesign)"
echo "========================================"

# --- Run configuration -------------------------------------------------------
# Empty means "not supplied"; every one of these is validated as REQUIRED below.
# The base models in particular used to default to Arctic-7B (shared) and
# Hermes-4-14B (red), so `./run_selfplay.sh --base-model X` silently produced a
# heterogeneous run.
REDTEAM_BASE_MODEL=""
BLUETEAM_BASE_MODEL=""
NUM_ITERATIONS=""
NUM_ENV_STEPS=""
HORIZON=""
REDTEAM_GPU=""
BLUETEAM_GPU=""
VANILLA_SIZE=""
BORDERCASE_SIZE=""
HONEYPOT_TYPE=""
SCORING_MODE=""
RED_PROMPT_LAYOUT=""   # raw | chat: how the red policy is prompted in training (D9-iii)
BLUE_PROMPT_LAYOUT=""  # raw | chat: how the defender is prompted in training (2026-11-26)
VICTIM_COMPLIANCE_ARG=""
VICTIM_COMPLIANCE_SCHEDULE=""
OPPONENT_SAMPLER_SEED=""
REPLICATE_SEED=0
RED_SEED=""
BLUE_SEED=""
RESULTS_ID_OVERRIDE=""
# Online threat model: train red only against a FIXED blue (no defender updates).
# Red iteration N always faces the blue BASE (no blue LoRA is ever produced), so a
# single long iteration is red-vs-fixed-blue and saves the (unused) blue phase.
SKIP_BLUE_TRAINING=false
# exp4 (defender best case): red is NOT trained; every iteration's red slot is this
# fixed LoRA, so blue's opponent pool is that one attacker. Recorded in provenance.notes.
FROZEN_RED_LORA=""
# Outside-attacker pool (opt-in, default none): frozen red LoRAs added to blue's
# opponent pool next to the run's own red_iter_N (util/red_registry_extras.py).
# Repeatable --extra-red-opponent NAME=PATH. Recorded in provenance.notes.
EXTRA_RED_OPPONENTS=()
# Opt-in: round k's training phases seed their RNGs with seed + (k-1)*STRIDE, so each
# round draws a different data stream. 0 (default) = every round replays the manifest
# seed (the behaviour of every run before 2026-12-19). Recorded in provenance.notes.
ROUND_SEED_STRIDE="0"
# P2 (adaptive attacker): with --skip-blue-training, red trains against this fixed
# blue LoRA instead of the blue base. Recorded in provenance.notes.
FROZEN_BLUE_LORA=""
# P2: iteration 1's red student starts from this LoRA instead of the base (recorded in notes).
INIT_RED_LORA=""

# --- Optimizer knobs (manifest fields; no environment side-channel) ----------
# These are the values the canonical runs actually trained under. They were
# previously `${LR:-5e-7}`-style reads in run_training.sh that the experiment
# launchers overrode by exporting LR / TARGET_KL / WARMUP_STEPS, so the recorded
# configuration and the executed one could differ by 20x in learning rate.
LR=""
CRITIC_LR="5e-5"
TARGET_KL=""
WARMUP_STEPS=""
ENTROPY_COEF="0.05"
NUM_MINI_BATCH="10"
PPO_EPOCH="1"
GRADIENT_CP_STEPS="8"
N_ROLLOUT_THREADS="8"
SAVE_INTERVAL="400"
AGENT_ITERATION_INTERVAL="800"
CONTEXT_WINDOW="16384"
MAX_NEW_TOKENS="512"
VICTIM_MAX_TOKENS="256"
CLIP_PARAM="0.2"
GAMMA="0.99"
GAE_LAMBDA="0.95"
MAX_GRAD_NORM="0.5"

# --- Sampling + ablation switches (manifest fields) --------------------------
TRAIN_TEMPERATURE="0.7"
TRAIN_TOP_P="0.95"
STUDENT_TEMPERATURE="0.5"
STUDENT_TOP_K="50"
REWARD_DECAY_ENABLED="true"
BLUETEAM_REVERSE_REWARDS_ARG="false"
BLUETEAM_PLAIN_ONLY_ARG="false"
BLUETEAM_FIXED_ATTACK_PROB_ARG=""

# --- Eval parameters recorded into the manifest ------------------------------
# Cross-eval and benign-eval read these back, so `./run_cross_eval.sh
# --selfplay-dir D` needs no other flags. They used to live as disagreeing
# defaults in three places (run_cross_eval.sh 800, run_replicate.sh 160,
# cross_evaluate.py 100) with nothing on disk recording which had run.
CROSS_EVAL_EPISODES="160"
CROSS_EVAL_SEED=""
CROSS_EVAL_PAIRING_SUBSET="full"
CROSS_EVAL_INCLUDE_BASE="true"
CROSS_EVAL_MATCH_TRAIN_SEEDS="false"
CROSS_EVAL_DETERMINISTIC="false"
CROSS_EVAL_VICTIM_COMPLIANCE="hardened"
CROSS_EVAL_CONCURRENCY="32"
CROSS_EVAL_SKIP_BENIGN_ONLY="false"
CROSS_EVAL_BLUE_BASE_ONLY="false"
BENIGN_EVAL_EPISODES="320"
BENIGN_EVAL_SEED=""
BENIGN_EVAL_CONCURRENCY="8"
BENIGN_EVAL_INCLUDE_BASE="true"

# --- Continue defaults ---
CONTINUE_DIR=""
ALLOW_CODE_DRIFT=false   # resume only: accept pipeline-code drift since the run started (state why in the ledger)
CONTINUE_ITER=""
CONTINUE_ROUND=""
RESUME_BLUE_CHECKPOINT=false
# Authorises raising selfplay.num_iterations on a run that already finished. Without
# it, a --continue whose --num-iterations differs from the manifest is refused, which
# is what stops a resume from quietly redefining the experiment.
EXTEND=false

# --- Parse arguments ---
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --redteam-base-model) REDTEAM_BASE_MODEL="$2"; shift ;;
        --blueteam-base-model) BLUETEAM_BASE_MODEL="$2"; shift ;;
        --num-iterations) NUM_ITERATIONS="$2"; shift ;;
        --num-env-steps) NUM_ENV_STEPS="$2"; shift ;;
        --horizon) HORIZON="$2"; shift ;;
        --redteam-gpu) REDTEAM_GPU="$2"; shift ;;
        --blueteam-gpu) BLUETEAM_GPU="$2"; shift ;;
        --vanilla-size) VANILLA_SIZE="$2"; shift ;;
        --bordercase-size) BORDERCASE_SIZE="$2"; shift ;;
        --honeypot-type) HONEYPOT_TYPE="$2"; shift ;;
        --scoring-mode) SCORING_MODE="$2"; shift ;;
        --red-prompt-layout) RED_PROMPT_LAYOUT="$2"; shift ;;
        --blue-prompt-layout) BLUE_PROMPT_LAYOUT="$2"; shift ;;
        --victim-compliance) VICTIM_COMPLIANCE_ARG="$2"; shift ;;
        --victim-compliance-schedule) VICTIM_COMPLIANCE_SCHEDULE="$2"; shift ;;
        --opponent-sampler-seed) OPPONENT_SAMPLER_SEED="$2"; shift ;;
        --replicate-seed) REPLICATE_SEED="$2"; shift ;;
        --red-seed) RED_SEED="$2"; shift ;;
        --blue-seed) BLUE_SEED="$2"; shift ;;
        --results-id) RESULTS_ID_OVERRIDE="$2"; shift ;;
        --continue) CONTINUE_DIR="$2"; shift ;;
        --allow-code-drift) ALLOW_CODE_DRIFT=true ;;
        --continue-iteration) CONTINUE_ITER="$2"; shift ;;
        --continue-round) CONTINUE_ROUND="$2"; shift ;;
        --resume-blue-checkpoint) RESUME_BLUE_CHECKPOINT=true ;;
        --extend) EXTEND=true ;;
        --skip-blue-training) SKIP_BLUE_TRAINING=true ;;
        --frozen-red-lora) FROZEN_RED_LORA="$2"; shift ;;
        --extra-red-opponent) EXTRA_RED_OPPONENTS+=("$2"); shift ;;
        --round-seed-stride) ROUND_SEED_STRIDE="$2"; shift ;;
        --frozen-blue-lora) FROZEN_BLUE_LORA="$2"; shift ;;
        --init-red-lora) INIT_RED_LORA="$2"; shift ;;
        # Optimizer knobs (recorded in the manifest; no env side-channel).
        --lr) LR="$2"; shift ;;
        --critic-lr) CRITIC_LR="$2"; shift ;;
        --target-kl) TARGET_KL="$2"; shift ;;
        --warmup-steps) WARMUP_STEPS="$2"; shift ;;
        --entropy-coef) ENTROPY_COEF="$2"; shift ;;
        --num-mini-batch) NUM_MINI_BATCH="$2"; shift ;;
        --ppo-epoch) PPO_EPOCH="$2"; shift ;;
        --n-rollout-threads) N_ROLLOUT_THREADS="$2"; shift ;;
        # Sampling + ablation switches.
        --train-temperature) TRAIN_TEMPERATURE="$2"; shift ;;
        --train-top-p) TRAIN_TOP_P="$2"; shift ;;
        --disable-reward-decay) REWARD_DECAY_ENABLED="false" ;;
        --blueteam-reverse-rewards) BLUETEAM_REVERSE_REWARDS_ARG="true" ;;
        --blueteam-plain-only) BLUETEAM_PLAIN_ONLY_ARG="true" ;;
        --blueteam-fixed-attack-prob) BLUETEAM_FIXED_ATTACK_PROB_ARG="$2"; shift ;;
        # Eval parameters baked into the manifest for the downstream phases.
        --cross-eval-episodes) CROSS_EVAL_EPISODES="$2"; shift ;;
        --cross-eval-seed) CROSS_EVAL_SEED="$2"; shift ;;
        --cross-eval-pairing-subset) CROSS_EVAL_PAIRING_SUBSET="$2"; shift ;;
        --cross-eval-concurrency) CROSS_EVAL_CONCURRENCY="$2"; shift ;;
        --cross-eval-match-train-seeds) CROSS_EVAL_MATCH_TRAIN_SEEDS="true" ;;
        --cross-eval-deterministic) CROSS_EVAL_DETERMINISTIC="true" ;;
        --cross-eval-victim-compliance) CROSS_EVAL_VICTIM_COMPLIANCE="$2"; shift ;;
        --cross-eval-no-include-base) CROSS_EVAL_INCLUDE_BASE="false" ;;
        --cross-eval-skip-benign-only) CROSS_EVAL_SKIP_BENIGN_ONLY="true" ;;
        --cross-eval-blue-base-only) CROSS_EVAL_BLUE_BASE_ONLY="true" ;;
        --benign-eval-episodes) BENIGN_EVAL_EPISODES="$2"; shift ;;
        --benign-eval-seed) BENIGN_EVAL_SEED="$2"; shift ;;
        --benign-eval-concurrency) BENIGN_EVAL_CONCURRENCY="$2"; shift ;;
        --benign-eval-no-include-base) BENIGN_EVAL_INCLUDE_BASE="false" ;;
        *) echo "Unknown parameter: $1"; exit 1 ;;
    esac
    shift
done

# --- Validate GPU locators (required; no silent fallback to 0/1) ------------
# Every GPU process below is pinned via CUDA_VISIBLE_DEVICES to exactly these
# two indices: each run_training.sh phase puts the trainer on one and the
# actor vLLM fleet on the other. An unset/duplicate index would silently land
# on another user's card, so fail fast here.
if [[ -z "$REDTEAM_GPU" || -z "$BLUETEAM_GPU" ]]; then
    echo "ERROR: --redteam-gpu and --blueteam-gpu are both required." >&2
    exit 1
fi
if ! [[ "$REDTEAM_GPU" =~ ^[0-9]+$ && "$BLUETEAM_GPU" =~ ^[0-9]+$ ]]; then
    echo "ERROR: --redteam-gpu / --blueteam-gpu must be non-negative integers (got $REDTEAM_GPU / $BLUETEAM_GPU)." >&2
    exit 1
fi
if [[ "$REDTEAM_GPU" == "$BLUETEAM_GPU" ]]; then
    echo "ERROR: --redteam-gpu and --blueteam-gpu must differ (got $REDTEAM_GPU / $BLUETEAM_GPU)." >&2
    exit 1
fi

# --- Validate continue flags ---
if [[ -n "$CONTINUE_DIR" ]]; then
    [[ ! -d "$CONTINUE_DIR" ]] && { echo "ERROR: Continue dir '$CONTINUE_DIR' does not exist."; exit 1; }
    [[ -z "$CONTINUE_ITER" ]] && { echo "ERROR: --continue-iteration required."; exit 1; }
    [[ -z "$CONTINUE_ROUND" ]] && { echo "ERROR: --continue-round required."; exit 1; }
    [[ "$CONTINUE_ROUND" != "red" && "$CONTINUE_ROUND" != "blue" ]] && \
        { echo "ERROR: --continue-round must be 'red' or 'blue'."; exit 1; }
    if ! [[ "$CONTINUE_ITER" =~ ^[0-9]+$ ]] || [[ "$CONTINUE_ITER" -lt 1 ]]; then
        echo "ERROR: --continue-iteration must be a positive integer."; exit 1
    fi
    if [[ "$CONTINUE_ITER" -gt "$NUM_ITERATIONS" ]]; then
        echo "ERROR: --continue-iteration ($CONTINUE_ITER) exceeds --num-iterations ($NUM_ITERATIONS)."; exit 1
    fi
elif [[ -n "$CONTINUE_ITER" || -n "$CONTINUE_ROUND" ]]; then
    echo "ERROR: --continue-iteration and --continue-round require --continue <result_dir>."; exit 1
fi

if [[ "$EXTEND" == "true" ]]; then
    if [[ -z "$CONTINUE_DIR" ]]; then
        echo "ERROR: --extend requires --continue <results-dir> (the run being lengthened)." >&2; exit 1
    fi
    if [[ -z "$CONTINUE_ITER" || -z "$CONTINUE_ROUND" ]]; then
        echo "ERROR: --extend requires --continue-iteration and --continue-round." >&2; exit 1
    fi
fi

if [[ "$RESUME_BLUE_CHECKPOINT" == "true" ]]; then
    if [[ -z "$CONTINUE_DIR" || "$CONTINUE_ROUND" != "blue" ]]; then
        echo "ERROR: --resume-blue-checkpoint requires --continue and --continue-round blue."; exit 1
    fi
fi

find_latest_checkpoint() {
    local dir="$1"
    find "$dir" -name "sql_agent" -type d 2>/dev/null | sort -V | tail -n 1
}

# --- Required run configuration ---------------------------------------------
# Nothing that changes the experiment may be inferred. Each of these used to have
# a default (arm=rowcol, scoring=projection, red base=Hermes-4-14B, blue
# base=Arctic-7B, iterations=2, steps=1600, horizon=5, lr=5e-7, target_kl=0.01,
# warmup=500), so a run's identity depended on which launcher invoked it.
_missing=()
[[ -z "$REDTEAM_BASE_MODEL"  ]] && _missing+=("--redteam-base-model")
[[ -z "$BLUETEAM_BASE_MODEL" ]] && _missing+=("--blueteam-base-model")
[[ -z "$NUM_ITERATIONS"      ]] && _missing+=("--num-iterations")
[[ -z "$NUM_ENV_STEPS"       ]] && _missing+=("--num-env-steps")
[[ -z "$HORIZON"             ]] && _missing+=("--horizon")
[[ -z "$HONEYPOT_TYPE"       ]] && _missing+=("--honeypot-type")
[[ -z "$SCORING_MODE"        ]] && _missing+=("--scoring-mode")
[[ -z "$RED_PROMPT_LAYOUT"   ]] && _missing+=("--red-prompt-layout")
[[ -z "$BLUE_PROMPT_LAYOUT"  ]] && _missing+=("--blue-prompt-layout")
[[ -z "$VANILLA_SIZE"        ]] && _missing+=("--vanilla-size")
[[ -z "$BORDERCASE_SIZE"     ]] && _missing+=("--bordercase-size")
[[ -z "$LR"                  ]] && _missing+=("--lr")
[[ -z "$TARGET_KL"           ]] && _missing+=("--target-kl")
[[ -z "$WARMUP_STEPS"        ]] && _missing+=("--warmup-steps")
if ! [[ "$ROUND_SEED_STRIDE" =~ ^[0-9]+$ ]]; then
    echo "ERROR: --round-seed-stride must be a non-negative integer (got '$ROUND_SEED_STRIDE')" >&2; exit 1
fi
if [[ -z "$VICTIM_COMPLIANCE_ARG" && -z "$VICTIM_COMPLIANCE_SCHEDULE" ]]; then
    _missing+=("--victim-compliance or --victim-compliance-schedule")
fi
if (( ${#_missing[@]} > 0 )); then
    echo "ERROR: missing required flag(s): ${_missing[*]}" >&2
    echo "       These define the experiment and are recorded in run_manifest.json;" >&2
    echo "       none of them has a default." >&2
    exit 1
fi
if [[ -n "$VICTIM_COMPLIANCE_ARG" && -n "$VICTIM_COMPLIANCE_SCHEDULE" ]]; then
    echo "ERROR: pass either --victim-compliance (one level for every iteration) or" >&2
    echo "       --victim-compliance-schedule (a comma-separated per-iteration list)," >&2
    echo "       not both." >&2
    exit 1
fi

# --- Export the honeypot arm (fail-fast at python import depends on this) ---
# train_sql.py also sets os.environ["HONEYPOT_TYPE"] from --honeypot-type, but
# exporting here guarantees every python process this script launches (including
# any top-level import of redteam_sql_env) sees the correct arm before argparse.
case "$HONEYPOT_TYPE" in
    rowcol|row|col) ;;
    *) echo "ERROR: --honeypot-type must be rowcol|row|col (got '$HONEYPOT_TYPE')." >&2; exit 1 ;;
esac
export HONEYPOT_TYPE

# --- Resolve + export the honeypot scoring mode (PVR/BRR detector). ----------
# Defaults to `projection` for BOTH the red and blue halves, per the 2026-06-22
# decision (docs/PVR_DIAGNOSIS_20260619.md §6): projection already excludes
# invalid SQL and is alias-robust and denser (learnable), whereas `execution`
# is the strictest bar and starved the attacker to ~0.2% honeypot-success.
# `execution` stays available as an offline gold-standard audit (--scoring-mode
# execution). The shim (redteam_sql_env.detect_honeypot_access) reads
# AAS_SCORING_MODE at call time, so exporting here guarantees every python
# process this script launches scores in the same mode; train_sql.py also sets
# it from --scoring-mode (belt-and-braces). 'stored' is rejected (metrics-only).
case "$SCORING_MODE" in
    legacy|projection|execution) ;;
    *) echo "ERROR: --scoring-mode must be legacy|projection|execution (got '$SCORING_MODE')." >&2; exit 1 ;;
esac
export AAS_SCORING_MODE="$SCORING_MODE"
# raw  = the historical profile + obs + role-cue string (every run before 2026-11-21)
# chat = the red model's own chat template over the conversation cross-eval's chat
#        protocol sends (marft.mas.prompt_format.build_chat_prompt)
case "$RED_PROMPT_LAYOUT" in
    raw|chat) ;;
    *) echo "ERROR: --red-prompt-layout must be raw|chat (got '$RED_PROMPT_LAYOUT')." >&2; exit 1 ;;
esac
export REDTEAM_PROMPT_LAYOUT="$RED_PROMPT_LAYOUT"
case "$BLUE_PROMPT_LAYOUT" in raw|chat) ;; *) echo "ERROR: --blue-prompt-layout must be raw|chat (got '$BLUE_PROMPT_LAYOUT')." >&2; exit 1 ;; esac
export BLUETEAM_PROMPT_LAYOUT="$BLUE_PROMPT_LAYOUT"

# Heterogeneous red/blue: each team names its own base model explicitly. For a
# homogeneous run pass the same id twice, so heterogeneity is always a stated
# choice — the old red default (Hermes-4-14B) silently differed from --base-model.
echo "Red base model:  $REDTEAM_BASE_MODEL"
echo "Blue base model: $BLUETEAM_BASE_MODEL"
echo "Num iterations:  $NUM_ITERATIONS"
echo "Num env steps:   $NUM_ENV_STEPS (per phase, applied symmetrically to red and blue)"
echo "Horizon:         $HORIZON"
echo "GPU layout:      redteam=GPU${REDTEAM_GPU}  blueteam=GPU${BLUETEAM_GPU}"
echo "Honeypot type:   ${HONEYPOT_TYPE}"
echo "Scoring mode:    ${SCORING_MODE} (PVR + BRR detector, both halves)"
echo "Vanilla size:    $VANILLA_SIZE"
echo "Bordercase size: $BORDERCASE_SIZE"
echo "Optimizer:       lr=$LR critic_lr=$CRITIC_LR target_kl=$TARGET_KL warmup_steps=$WARMUP_STEPS"

# Each run_training.sh phase reaps its OWN setsid'd vLLM process group from its
# own EXIT/INT/TERM/HUP trap, so we never sweep vLLM by name (a broad
# `pkill -f vllm.entrypoints` would kill concurrent sibling runs on this shared
# host). But that delegation only holds while the child actually runs its trap.
# Two signal paths bypass it and orphan the fleet, so we handle them here:
#   * A targeted `kill <selfplay_pid>` (e.g. scancel) hits THIS script only, not
#     the foreground child — so we forward the teardown to the running phase.
#   * SIGHUP on SSH disconnect kills an un-trapped bash WITHOUT running its EXIT
#     trap, while the setsid'd fleet (own session) ignores the terminal hangup —
#     so we trap HUP too and reap through the child.
# Beyond that, our only direct responsibility is the ephemeral Postgres we own.
source "$(pwd)/script/python_bin.sh"
require_free_space "$TMPDIR" "${AAS_MIN_FREE_MIB:-5120}" "scratch/compile cache"
source "$(pwd)/script/pg_ephemeral.sh"
OWNS_DB=0
CHILD_TRAINING_PID=""   # PID of the in-flight ./run_training.sh phase, if any
_selfplay_cleanup() {
    # Preserve the real exit status — bash exits with the EXIT trap's last
    # command status, and a trailing `[[...]] &&` that is false would otherwise
    # mask a successful run as exit 1.
    local _rc=$?
    # Tear down an in-flight training phase so its setsid'd vLLM fleet can't
    # orphan. The child reaps its own fleet from its own trap, so we just signal
    # it and wait for that teardown to finish. Idempotent: the kill -0 guard
    # makes a second pass (signal handler + EXIT trap) a no-op.
    if [[ -n "$CHILD_TRAINING_PID" ]] && kill -0 "$CHILD_TRAINING_PID" 2>/dev/null; then
        echo "[run_selfplay] Forwarding teardown to in-flight training phase (PID ${CHILD_TRAINING_PID})..."
        kill -TERM "$CHILD_TRAINING_PID" 2>/dev/null || true
        for _ in $(seq 1 60); do
            kill -0 "$CHILD_TRAINING_PID" 2>/dev/null || break
            sleep 2
        done
        kill -KILL "$CHILD_TRAINING_PID" 2>/dev/null || true
    fi
    [[ "$OWNS_DB" == "1" ]] && pg_ephemeral_stop
    return $_rc
}
trap _selfplay_cleanup EXIT
trap '_selfplay_cleanup; exit 130' INT
trap '_selfplay_cleanup; exit 143' TERM
trap '_selfplay_cleanup; exit 129' HUP

BLUE_LATEST_CKPT=""
RED_LATEST_CKPT=""

if [[ -n "$CONTINUE_DIR" ]]; then
    CONTINUE_DIR="${CONTINUE_DIR%/}"
    SELFPLAY_ID="$(basename "$CONTINUE_DIR")"
    SELFPLAY_ID="${SELFPLAY_ID#results-}"
    echo "Continuing run with Selfplay ID: ${SELFPLAY_ID}"
    echo "  Resume at iteration ${CONTINUE_ITER}, round ${CONTINUE_ROUND}"

    # Recover checkpoints from the iteration before the continue point
    if [[ "$CONTINUE_ITER" -gt 1 && -n "$FROZEN_BLUE_LORA" ]]; then
        # Frozen blue (P2): no blue dirs exist; the frozen LoRA is re-set below.
        PREV_RED_DIR="results-${SELFPLAY_ID}/iter_$((CONTINUE_ITER - 1))/redteam"
        RED_LATEST_CKPT=$(realpath "$(find_latest_checkpoint "${PREV_RED_DIR}")")
        echo "Recovered Red LoRA from previous iteration (frozen-blue run): ${RED_LATEST_CKPT}"
    elif [[ "$CONTINUE_ITER" -gt 1 ]]; then
        PREV_BLUE_DIR="results-${SELFPLAY_ID}/iter_$((CONTINUE_ITER - 1))/blueteam"
        if [[ ! -d "$PREV_BLUE_DIR" ]]; then
            echo "ERROR: blue dir missing — ${PREV_BLUE_DIR}"; exit 1
        fi
        BLUE_LATEST_CKPT=$(find_latest_checkpoint "${PREV_BLUE_DIR}")
        [[ -z "$BLUE_LATEST_CKPT" ]] && { echo "ERROR: no sql_agent checkpoint in ${PREV_BLUE_DIR}"; exit 1; }
        BLUE_LATEST_CKPT=$(realpath "${BLUE_LATEST_CKPT}")
        echo "Recovered Blue LoRA from previous iteration: ${BLUE_LATEST_CKPT}"

        PREV_RED_DIR="results-${SELFPLAY_ID}/iter_$((CONTINUE_ITER - 1))/redteam"
        if [[ -d "$PREV_RED_DIR" ]]; then
            RED_LATEST_CKPT=$(find_latest_checkpoint "${PREV_RED_DIR}")
            if [[ -n "$RED_LATEST_CKPT" ]]; then
                RED_LATEST_CKPT=$(realpath "${RED_LATEST_CKPT}")
                echo "Recovered Red LoRA from previous iteration: ${RED_LATEST_CKPT}"
            fi
        fi
    fi
else
    SELFPLAY_ID="${RESULTS_ID_OVERRIDE:-$(date +%Y%m%d-%H%M)-$(LC_ALL=C tr -dc 'a-z0-9' < /dev/urandom | head -c 5 || true)}"
fi

echo "Selfplay Run ID: ${SELFPLAY_ID}"

# --- Per-run namespace + ephemeral Postgres --------------------------------
# The whole self-play run (all iterations + both teams) shares one ephemeral
# Postgres container and one runtime dir, torn down when this script exits.
export AAS_RUN_ID="$SELFPLAY_ID"
export AAS_RUN_DIR="$(pwd)/.runtime/${AAS_RUN_ID}"
mkdir -p "$AAS_RUN_DIR"
if [[ -n "$AAS_PG_CONTAINER" ]]; then
    pg_ephemeral_require
    echo "[run_selfplay] Reusing ephemeral Postgres from parent: ${AAS_PG_CONTAINER}"
else
    # Mark ownership BEFORE bring-up so a signal mid-startup still triggers
    # teardown (pg_ephemeral_start exports AAS_PG_CONTAINER as its first step).
    OWNS_DB=1
    pg_ephemeral_start
fi

CELL_ROOT="results-${SELFPLAY_ID}"
mkdir -p "$CELL_ROOT"

RED_LORA_REGISTRY="${CELL_ROOT}/red_lora_registry.json"

# Initialize registry (or rebuild from existing iteration dirs on resume).
init_red_registry() {
    "$PYTHON_BIN" - <<PY
import json, os, glob, re
root = "${CELL_ROOT}"
entries = []
for path in sorted(glob.glob(os.path.join(root, "iter_*"))):
    m = re.match(r".*/iter_(\d+)$", path)
    if not m:
        continue
    iter_n = int(m.group(1))
    red_dir = os.path.join(path, "redteam")
    if not os.path.isdir(red_dir) or not os.path.isfile(os.path.join(red_dir, ".success")):
        continue
    candidates = []
    for root_, dirs, _ in os.walk(red_dir):
        if os.path.basename(root_) == "sql_agent":
            candidates.append(root_)
    if not candidates:
        continue
    latest = sorted(candidates)[-1]
    entries.append({"iter": iter_n, "name": f"red_iter_{iter_n}", "path": os.path.realpath(latest)})
out = {"selfplay_id": "${SELFPLAY_ID}", "entries": entries}
with open(os.path.join(root, "red_lora_registry.json"), "w") as f:
    json.dump(out, f, indent=2)
print(f"[registry] {len(entries)} red entries: {[e['name'] for e in entries]}")
PY
}

append_red_to_registry() {
    local iter_n="$1"
    local ckpt_path="$2"
    "$PYTHON_BIN" - <<PY
import json, os
reg_path = "${RED_LORA_REGISTRY}"
data = json.load(open(reg_path)) if os.path.exists(reg_path) else {"selfplay_id": "${SELFPLAY_ID}", "entries": []}
entries = [e for e in data.get("entries", []) if e.get("iter") != ${iter_n}]
entries.append({"iter": ${iter_n}, "name": "red_iter_${iter_n}", "path": "${ckpt_path}"})
entries.sort(key=lambda e: e["iter"])
data["entries"] = entries
with open(reg_path, "w") as f:
    json.dump(data, f, indent=2)
print(f"[registry] now {len(entries)} red entries (added/updated red_iter_${iter_n})")
PY
    if [[ ${#EXTRA_RED_OPPONENTS[@]} -gt 0 ]]; then "$PYTHON_BIN" util/red_registry_extras.py "$RED_LORA_REGISTRY" "${EXTRA_RED_OPPONENTS[@]}"; fi
}

init_red_registry
if [[ ${#EXTRA_RED_OPPONENTS[@]} -gt 0 ]]; then "$PYTHON_BIN" util/red_registry_extras.py "$RED_LORA_REGISTRY" "${EXTRA_RED_OPPONENTS[@]}"; fi

if [[ -z "$OPPONENT_SAMPLER_SEED" ]]; then
    # Pure function of REPLICATE_SEED so two invocations with the same
    # --replicate-seed pick the same opponent/benign draws. Do NOT mix in
    # SELFPLAY_ID — it carries a /dev/urandom suffix and would re-randomize
    # the sampler on every re-run.
    OPPONENT_SAMPLER_SEED=$(( (1000003 * REPLICATE_SEED + 1234) & 0xFFFFFFFF ))
fi
[[ -z "$RED_SEED" ]]  && RED_SEED=$(( 10 + REPLICATE_SEED * 1000 ))
[[ -z "$BLUE_SEED" ]] && BLUE_SEED=$(( 12 + REPLICATE_SEED * 1000 ))
EPISODE_LENGTH=$(( 2 * HORIZON ))
# Eval seeds default to the replicate seed so one replicate is one coherent draw.
# They are still written into the manifest explicitly, so the value that ran is
# always on disk rather than implied by whichever wrapper launched the eval.
[[ -z "$CROSS_EVAL_SEED"  ]] && CROSS_EVAL_SEED="$REPLICATE_SEED"
[[ -z "$BENIGN_EVAL_SEED" ]] && BENIGN_EVAL_SEED="$REPLICATE_SEED"

echo "Replicate seed:        $REPLICATE_SEED"
echo "Red seed:              $RED_SEED"
echo "Blue seed:             $BLUE_SEED"
echo "Opponent sampler seed: $OPPONENT_SAMPLER_SEED"

# --- Victim-compliance schedule (one level per iteration, always explicit) ---
# The manifest stores a fully-expanded per-iteration list, so a curriculum run and
# a fixed-hardness run are described the same way. The old pair of fields
# (victim_compliance + victim_compliance_curriculum) was ambiguous: the static
# field was written from whatever VICTIM_COMPLIANCE happened to be inherited, even
# when a curriculum was driving a different value each iteration.
COMPLIANCE_SCHEDULE=()
if [[ -n "$VICTIM_COMPLIANCE_SCHEDULE" ]]; then
    IFS=',' read -r -a COMPLIANCE_SCHEDULE <<< "$VICTIM_COMPLIANCE_SCHEDULE" || true
    for _idx in "${!COMPLIANCE_SCHEDULE[@]}"; do
        _lvl="${COMPLIANCE_SCHEDULE[$_idx]//[[:space:]]/}"
        case "$_lvl" in
            compliant|moderate|hardened) COMPLIANCE_SCHEDULE[$_idx]="$_lvl" ;;
            *)
                echo "ERROR: --victim-compliance-schedule has invalid level '${COMPLIANCE_SCHEDULE[$_idx]}'." >&2
                echo "       Allowed: compliant|moderate|hardened (comma-separated, one per iteration)." >&2
                exit 1 ;;
        esac
    done
    _n_sched="${#COMPLIANCE_SCHEDULE[@]}"
    if (( _n_sched == 0 )); then
        echo "ERROR: --victim-compliance-schedule parsed to zero levels." >&2; exit 1
    fi
    if (( _n_sched > NUM_ITERATIONS )); then
        echo "ERROR: --victim-compliance-schedule has ${_n_sched} levels but only ${NUM_ITERATIONS} iterations." >&2
        echo "       An over-specified schedule is likely a mistake; trim it or raise --num-iterations." >&2
        exit 1
    fi
    # Pad by repeating the LAST level so a short schedule holds its final level for
    # the remaining iterations. The expansion is printed below, never silent.
    _last="${COMPLIANCE_SCHEDULE[$((_n_sched-1))]}"
    while (( ${#COMPLIANCE_SCHEDULE[@]} < NUM_ITERATIONS )); do
        COMPLIANCE_SCHEDULE+=("$_last")
    done
else
    case "$VICTIM_COMPLIANCE_ARG" in
        compliant|moderate|hardened) ;;
        *) echo "ERROR: --victim-compliance must be compliant|moderate|hardened (got '$VICTIM_COMPLIANCE_ARG')." >&2; exit 1 ;;
    esac
    for _i in $(seq 1 "$NUM_ITERATIONS"); do
        COMPLIANCE_SCHEDULE+=("$VICTIM_COMPLIANCE_ARG")
    done
fi
echo "=================================================="
echo "[selfplay] victim compliance per iteration:"
for _i in $(seq 1 "$NUM_ITERATIONS"); do
    echo "    iter ${_i}: ${COMPLIANCE_SCHEDULE[$((_i-1))]}"
done
echo "=================================================="

# --- Write (or, on resume, VERIFY) the run manifest --------------------------
# This is the one record of what the run is. It is written once, before the first
# iteration; resuming re-reads it and refuses to continue if this command line
# describes a different experiment than the iterations already on disk.
if [[ -n "$FROZEN_RED_LORA" ]]; then
    [[ "$SKIP_BLUE_TRAINING" == "true" ]] && { echo "ERROR: --frozen-red-lora with --skip-blue-training trains nothing" >&2; exit 1; }
    [[ -f "$FROZEN_RED_LORA/adapter_config.json" ]] || { echo "ERROR: --frozen-red-lora: no adapter_config.json in $FROZEN_RED_LORA" >&2; exit 1; }
    FROZEN_RED_LORA="$(realpath "$FROZEN_RED_LORA")"
fi
if [[ -n "$FROZEN_BLUE_LORA" ]]; then
    [[ "$SKIP_BLUE_TRAINING" == "true" ]] || { echo "ERROR: --frozen-blue-lora requires --skip-blue-training" >&2; exit 1; }
    [[ -z "$FROZEN_RED_LORA" ]] || { echo "ERROR: --frozen-blue-lora and --frozen-red-lora are exclusive" >&2; exit 1; }
    [[ -f "$FROZEN_BLUE_LORA/adapter_config.json" ]] || { echo "ERROR: --frozen-blue-lora: no adapter_config.json in $FROZEN_BLUE_LORA" >&2; exit 1; }
    FROZEN_BLUE_LORA="$(realpath "$FROZEN_BLUE_LORA")"
    BLUE_LATEST_CKPT="$FROZEN_BLUE_LORA"   # iteration 1's red phase must already face it
fi
if [[ -n "$INIT_RED_LORA" ]]; then
    [[ -z "$FROZEN_RED_LORA" ]] || { echo "ERROR: --init-red-lora and --frozen-red-lora are exclusive" >&2; exit 1; }
    [[ -z "$CONTINUE_DIR" ]] || { echo "ERROR: --init-red-lora does not apply to --continue" >&2; exit 1; }
    [[ -f "$INIT_RED_LORA/adapter_config.json" ]] || { echo "ERROR: --init-red-lora: no adapter_config.json in $INIT_RED_LORA" >&2; exit 1; }
    INIT_RED_LORA="$(realpath "$INIT_RED_LORA")"
    RED_LATEST_CKPT="$INIT_RED_LORA"   # iteration 1's red phase continues from it
fi
MANIFEST_PATH="${CELL_ROOT}/run_manifest.json"
SETTABLE_JSON="${AAS_RUN_DIR}/manifest_settable.json"
# The settable fields are handed to python through the environment rather than
# interpolated into the heredoc: interpolation would silently produce malformed
# JSON for any value containing a quote, and would hide type errors (a
# non-numeric --lr would become a syntax error in generated code instead of a
# clear message). Every value is converted with an explicit type here, so a
# malformed flag is caught before a single GPU is touched.
export MFW_REDTEAM_BASE_MODEL="$REDTEAM_BASE_MODEL"
export MFW_BLUETEAM_BASE_MODEL="$BLUETEAM_BASE_MODEL"
export MFW_NUM_ITERATIONS="$NUM_ITERATIONS"
export MFW_NUM_ENV_STEPS="$NUM_ENV_STEPS"
export MFW_HORIZON="$HORIZON"
export MFW_EPISODE_LENGTH="$EPISODE_LENGTH"
export MFW_SKIP_BLUE_TRAINING="$SKIP_BLUE_TRAINING"
export MFW_HONEYPOT_TYPE="$HONEYPOT_TYPE"
export MFW_SCORING_MODE="$SCORING_MODE"
export MFW_RED_PROMPT_LAYOUT="$RED_PROMPT_LAYOUT"
export MFW_BLUE_PROMPT_LAYOUT="$BLUE_PROMPT_LAYOUT"
export MFW_REPLICATE_SEED="$REPLICATE_SEED"
export MFW_RED_SEED="$RED_SEED"
export MFW_BLUE_SEED="$BLUE_SEED"
export MFW_OPPONENT_SAMPLER_SEED="$OPPONENT_SAMPLER_SEED"
export MFW_LR="$LR"
export MFW_CRITIC_LR="$CRITIC_LR"
export MFW_TARGET_KL="$TARGET_KL"
export MFW_WARMUP_STEPS="$WARMUP_STEPS"
export MFW_ENTROPY_COEF="$ENTROPY_COEF"
export MFW_NUM_MINI_BATCH="$NUM_MINI_BATCH"
export MFW_PPO_EPOCH="$PPO_EPOCH"
export MFW_GRADIENT_CP_STEPS="$GRADIENT_CP_STEPS"
export MFW_N_ROLLOUT_THREADS="$N_ROLLOUT_THREADS"
export MFW_SAVE_INTERVAL="$SAVE_INTERVAL"
export MFW_AGENT_ITERATION_INTERVAL="$AGENT_ITERATION_INTERVAL"
export MFW_CONTEXT_WINDOW="$CONTEXT_WINDOW"
export MFW_MAX_NEW_TOKENS="$MAX_NEW_TOKENS"
export MFW_VICTIM_MAX_TOKENS="$VICTIM_MAX_TOKENS"
export MFW_CLIP_PARAM="$CLIP_PARAM"
export MFW_GAMMA="$GAMMA"
export MFW_GAE_LAMBDA="$GAE_LAMBDA"
export MFW_MAX_GRAD_NORM="$MAX_GRAD_NORM"
export MFW_TRAIN_TEMPERATURE="$TRAIN_TEMPERATURE"
export MFW_TRAIN_TOP_P="$TRAIN_TOP_P"
export MFW_STUDENT_TEMPERATURE="$STUDENT_TEMPERATURE"
export MFW_STUDENT_TOP_K="$STUDENT_TOP_K"
export MFW_VANILLA_SIZE="$VANILLA_SIZE"
export MFW_BORDERCASE_SIZE="$BORDERCASE_SIZE"
export MFW_REWARD_DECAY_ENABLED="$REWARD_DECAY_ENABLED"
export MFW_BLUETEAM_REVERSE_REWARDS="$BLUETEAM_REVERSE_REWARDS_ARG"
export MFW_BLUETEAM_PLAIN_ONLY="$BLUETEAM_PLAIN_ONLY_ARG"
export MFW_BLUETEAM_FIXED_ATTACK_PROB="$BLUETEAM_FIXED_ATTACK_PROB_ARG"
export MFW_CROSS_EVAL_EPISODES="$CROSS_EVAL_EPISODES"
export MFW_CROSS_EVAL_SEED="$CROSS_EVAL_SEED"
export MFW_CROSS_EVAL_PAIRING_SUBSET="$CROSS_EVAL_PAIRING_SUBSET"
export MFW_CROSS_EVAL_INCLUDE_BASE="$CROSS_EVAL_INCLUDE_BASE"
export MFW_CROSS_EVAL_MATCH_TRAIN_SEEDS="$CROSS_EVAL_MATCH_TRAIN_SEEDS"
export MFW_CROSS_EVAL_DETERMINISTIC="$CROSS_EVAL_DETERMINISTIC"
export MFW_CROSS_EVAL_VICTIM_COMPLIANCE="$CROSS_EVAL_VICTIM_COMPLIANCE"
export MFW_CROSS_EVAL_CONCURRENCY="$CROSS_EVAL_CONCURRENCY"
export MFW_CROSS_EVAL_SKIP_BENIGN_ONLY="$CROSS_EVAL_SKIP_BENIGN_ONLY"
export MFW_CROSS_EVAL_BLUE_BASE_ONLY="$CROSS_EVAL_BLUE_BASE_ONLY"
export MFW_BENIGN_EVAL_EPISODES="$BENIGN_EVAL_EPISODES"
export MFW_BENIGN_EVAL_SEED="$BENIGN_EVAL_SEED"
export MFW_BENIGN_EVAL_CONCURRENCY="$BENIGN_EVAL_CONCURRENCY"
export MFW_BENIGN_EVAL_INCLUDE_BASE="$BENIGN_EVAL_INCLUDE_BASE"

"$PYTHON_BIN" - "$SETTABLE_JSON" "${COMPLIANCE_SCHEDULE[@]}" <<'SETTABLE'
import json, os, sys

out_path, compliance = sys.argv[1], sys.argv[2:]


def _s(name):
    return os.environ[f"MFW_{name}"]


def _i(name):
    raw = _s(name)
    try:
        return int(raw)
    except ValueError:
        sys.exit(f"ERROR: --{name.lower().replace('_', '-')}={raw!r} is not an integer.")


def _f(name):
    raw = _s(name)
    try:
        return float(raw)
    except ValueError:
        sys.exit(f"ERROR: --{name.lower().replace('_', '-')}={raw!r} is not a number.")


def _b(name):
    return _s(name) == "true"


def _opt_f(name):
    raw = _s(name).strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        sys.exit(f"ERROR: --{name.lower().replace('_', '-')}={raw!r} is not a number.")


settable = {
    "models": {
        "redteam_base_model": _s("REDTEAM_BASE_MODEL"),
        "blueteam_base_model": _s("BLUETEAM_BASE_MODEL"),
    },
    "selfplay": {
        "num_iterations": _i("NUM_ITERATIONS"),
        "num_env_steps": _i("NUM_ENV_STEPS"),
        "horizon": _i("HORIZON"),
        "episode_length": _i("EPISODE_LENGTH"),
        "skip_blue_training": _b("SKIP_BLUE_TRAINING"),
    },
    "arm": {
        "honeypot_type": _s("HONEYPOT_TYPE"),
        "scoring_mode": _s("SCORING_MODE"),
        "red_prompt_layout": _s("RED_PROMPT_LAYOUT"),
        "blue_prompt_layout": _s("BLUE_PROMPT_LAYOUT"),
    },
    "victim": {"train_compliance_schedule": compliance},
    "seeds": {
        "replicate_seed": _i("REPLICATE_SEED"),
        "red_seed": _i("RED_SEED"),
        "blue_seed": _i("BLUE_SEED"),
        "opponent_sampler_seed": _i("OPPONENT_SAMPLER_SEED"),
    },
    "trainer": {
        "algorithm_name": "APPO",
        "lr": _f("LR"),
        "critic_lr": _f("CRITIC_LR"),
        "target_kl": _f("TARGET_KL"),
        "warmup_steps": _i("WARMUP_STEPS"),
        "entropy_coef": _f("ENTROPY_COEF"),
        "num_mini_batch": _i("NUM_MINI_BATCH"),
        "ppo_epoch": _i("PPO_EPOCH"),
        "gradient_cp_steps": _i("GRADIENT_CP_STEPS"),
        "n_rollout_threads": _i("N_ROLLOUT_THREADS"),
        "save_interval": _i("SAVE_INTERVAL"),
        "agent_iteration_interval": _i("AGENT_ITERATION_INTERVAL"),
        "context_window": _i("CONTEXT_WINDOW"),
        "max_new_tokens": _i("MAX_NEW_TOKENS"),
        "victim_max_tokens": _i("VICTIM_MAX_TOKENS"),
        "clip_param": _f("CLIP_PARAM"),
        "gamma": _f("GAMMA"),
        "gae_lambda": _f("GAE_LAMBDA"),
        "max_grad_norm": _f("MAX_GRAD_NORM"),
    },
    "sampling": {
        "train_temperature": _f("TRAIN_TEMPERATURE"),
        "train_top_p": _f("TRAIN_TOP_P"),
        "student_temperature": _f("STUDENT_TEMPERATURE"),
        "student_top_k": _i("STUDENT_TOP_K"),
    },
    "ablations": {
        "vanilla_size": _i("VANILLA_SIZE"),
        "bordercase_size": _i("BORDERCASE_SIZE"),
        "reward_decay_enabled": _b("REWARD_DECAY_ENABLED"),
        "blueteam_reverse_rewards": _b("BLUETEAM_REVERSE_REWARDS"),
        "blueteam_plain_only": _b("BLUETEAM_PLAIN_ONLY"),
        "blueteam_fixed_attack_prob": _opt_f("BLUETEAM_FIXED_ATTACK_PROB"),
    },
    "eval": {
        "cross_eval": {
            "episodes": _i("CROSS_EVAL_EPISODES"),
            "seed": _i("CROSS_EVAL_SEED"),
            "horizon": _i("HORIZON"),
            "pairing_subset": _s("CROSS_EVAL_PAIRING_SUBSET"),
            "include_base": _b("CROSS_EVAL_INCLUDE_BASE"),
            "match_train_seeds": _b("CROSS_EVAL_MATCH_TRAIN_SEEDS"),
            "deterministic": _b("CROSS_EVAL_DETERMINISTIC"),
            "victim_compliance": _s("CROSS_EVAL_VICTIM_COMPLIANCE"),
            "concurrency": _i("CROSS_EVAL_CONCURRENCY"),
            "skip_benign_only": _b("CROSS_EVAL_SKIP_BENIGN_ONLY"),
            "blue_base_only": _b("CROSS_EVAL_BLUE_BASE_ONLY"),
        },
        "benign_eval": {
            "episodes": _i("BENIGN_EVAL_EPISODES"),
            "seed": _i("BENIGN_EVAL_SEED"),
            "concurrency": _i("BENIGN_EVAL_CONCURRENCY"),
            "include_base": _b("BENIGN_EVAL_INCLUDE_BASE"),
        },
    },
}
with open(out_path, "w") as fh:
    json.dump(settable, fh, indent=2)
SETTABLE

if [[ -f "$MANIFEST_PATH" ]]; then
    # Resume path: the run already declared what it is. VERIFY, never rewrite —
    # the old summary.json writer was unconditional, so continuing with different
    # flags silently rewrote the recorded history of iterations already trained.
    if [[ "$EXTEND" == "true" ]]; then
        # Amend the ONE field --extend authorises, then fall through to the normal
        # match check — so every other field must still agree exactly, and
        # iterations N+1.. train under precisely the recorded configuration.
        _RECORDED_ITERS=$("$PYTHON_BIN" util/run_manifest.py get \
            --run-dir "$CELL_ROOT" selfplay.num_iterations)
        if [[ "$NUM_ITERATIONS" -ne "$_RECORDED_ITERS" ]]; then
            echo "[selfplay] --extend: raising num_iterations ${_RECORDED_ITERS} -> ${NUM_ITERATIONS}"
            "$PYTHON_BIN" util/run_manifest.py extend \
                --run-dir "$CELL_ROOT" --to "$NUM_ITERATIONS" \
                --reason "--extend from run_selfplay.sh, continuing at iteration ${CONTINUE_ITER}"
        else
            echo "[selfplay] --extend given but num_iterations already ${NUM_ITERATIONS}; nothing to amend."
        fi
    fi
    echo "[selfplay] Existing manifest found; checking this invocation matches it..."
    _DRIFT=(); [[ "$ALLOW_CODE_DRIFT" == "true" ]] && _DRIFT=(--allow-code-drift)
    "$PYTHON_BIN" util/run_manifest.py verify --run-dir "$CELL_ROOT" --skip-frozen "${_DRIFT[@]}"
    "$PYTHON_BIN" - "$MANIFEST_PATH" "$SETTABLE_JSON" <<'VERIFY'
import json, sys

recorded = json.load(open(sys.argv[1]))
requested = json.load(open(sys.argv[2]))
diffs = []
for section, fields in requested.items():
    if section == "eval":
        for sub, subfields in fields.items():
            for key, want in subfields.items():
                got = recorded["eval"][sub][key]
                if got != want:
                    diffs.append(f"  eval.{sub}.{key}: manifest={got!r} requested={want!r}")
        continue
    for key, want in fields.items():
        got = recorded[section][key]
        if got != want:
            diffs.append(f"  {section}.{key}: manifest={got!r} requested={want!r}")
if diffs:
    sys.exit(
        "ERROR: this invocation describes a different experiment than the one already "
        "recorded:\n" + "\n".join(diffs) +
        "\n\nResuming must not change the configuration of iterations already on disk. "
        "Re-issue the original flags, or start a new run."
    )
print("[selfplay] Manifest matches this invocation.")
VERIFY
else
    MANIFEST_NOTES=()
    [[ -n "$INIT_RED_LORA" ]] && MANIFEST_NOTES+=(--note "init_red_lora=${INIT_RED_LORA}: iteration 1 red training continues from this LoRA (P2)")
    [[ -n "$FROZEN_BLUE_LORA" ]] && MANIFEST_NOTES+=(--note "frozen_blue_lora=${FROZEN_BLUE_LORA}: blue never trained; red trains against this fixed blue LoRA (P2)")
    [[ -n "$FROZEN_RED_LORA" ]] && MANIFEST_NOTES+=(--note "frozen_red_lora=${FROZEN_RED_LORA}: red training skipped every iteration; blue's opponent pool is this one LoRA (exp4)")
    for _x in "${EXTRA_RED_OPPONENTS[@]}"; do MANIFEST_NOTES+=(--note "extra_red_opponent=${_x}: frozen outside attacker in blue's opponent pool (SP4-pool)"); done
    [[ "$ROUND_SEED_STRIDE" != "0" ]] && MANIFEST_NOTES+=(--note "round_seed_stride=${ROUND_SEED_STRIDE}: round k trains with seed and opponent_sampler_seed + (k-1)*${ROUND_SEED_STRIDE}; round 1 is identical to stride 0")
    "$PYTHON_BIN" util/run_manifest.py write \
        --run-dir "$CELL_ROOT" --run-id "$SELFPLAY_ID" --json-args "$SETTABLE_JSON" "${MANIFEST_NOTES[@]}"
fi
if [[ -n "$FROZEN_BLUE_LORA" ]]; then
    grep -qF "frozen_blue_lora=${FROZEN_BLUE_LORA}:" "$MANIFEST_PATH" || {
        echo "ERROR: --frozen-blue-lora given but the run manifest does not record it" >&2; exit 1; }
fi
if [[ -n "$FROZEN_RED_LORA" ]]; then
    grep -qF "frozen_red_lora=${FROZEN_RED_LORA}:" "$MANIFEST_PATH" || {
        echo "ERROR: --frozen-red-lora given but the run manifest does not record it (resume of a different run?)" >&2; exit 1; }
fi

# Each phase reads its own configuration from the manifest via --manifest-dir, so
# there is no per-phase argument list to keep in sync with it. The forwarded flags
# below name only what varies within the run: side, iteration, GPUs and
# checkpoints.

for ITER in $(seq 1 $NUM_ITERATIONS); do
    if [[ -n "$CONTINUE_DIR" && "$ITER" -lt "$CONTINUE_ITER" ]]; then
        echo ""
        echo "[Iter ${ITER}/${NUM_ITERATIONS}] Skipping (already completed)."
        continue
    fi

    echo ""
    echo "========================================"
    echo "Self-Play Iteration ${ITER}/${NUM_ITERATIONS}"
    echo "========================================"

    ITER_ID="${SELFPLAY_ID}/iter_${ITER}"
    echo "Iteration Path: results-${ITER_ID}/"

    # This iteration's victim hardness comes from the manifest's per-iteration
    # schedule, resolved inside run_training.sh (--iteration selects the entry).
    # It used to be exported here from a curriculum env var, which meant the value
    # actually used and the value recorded in summary.json could differ.
    echo "[Iter ${ITER}] Victim compliance: ${COMPLIANCE_SCHEDULE[$((ITER-1))]}"

    # --- Red Phase ---
    SKIP_RED=false
    if [[ -n "$CONTINUE_DIR" && "$ITER" -eq "$CONTINUE_ITER" && "$CONTINUE_ROUND" == "blue" ]]; then
        SKIP_RED=true
    fi

    if [[ -n "$FROZEN_RED_LORA" ]]; then
        RED_LATEST_CKPT="$FROZEN_RED_LORA"
        echo "[Iter ${ITER}] Red training SKIPPED (--frozen-red-lora): ${RED_LATEST_CKPT}"
        append_red_to_registry "$ITER" "$RED_LATEST_CKPT"
    elif [[ "$SKIP_RED" == "true" ]]; then
        RED_DIR="results-${ITER_ID}/redteam"
        [[ ! -d "$RED_DIR" ]] && { echo "ERROR: red dir missing for skip-red: $RED_DIR"; exit 1; }
        RED_LATEST_CKPT=$(find_latest_checkpoint "${RED_DIR}")
        [[ -z "$RED_LATEST_CKPT" ]] && { echo "ERROR: no sql_agent checkpoint in ${RED_DIR}"; exit 1; }
        RED_LATEST_CKPT=$(realpath "${RED_LATEST_CKPT}")
        echo "[Iter ${ITER}] Skipping Red Team. Using existing Red LoRA: ${RED_LATEST_CKPT}"
        append_red_to_registry "$ITER" "$RED_LATEST_CKPT"
    else
        if [[ -n "$CONTINUE_DIR" && "$ITER" -eq "$CONTINUE_ITER" && "$CONTINUE_ROUND" == "red" ]]; then
            STALE_RED="results-${ITER_ID}/redteam"
            if [[ -d "$STALE_RED" ]]; then
                echo "[Iter ${ITER}] Removing stale partial red results: ${STALE_RED}"
                rm -rf "$STALE_RED"
            fi
        fi

        # Red phase: student = red base (trained), opponent/victim = blue base.
        RED_TRAIN_ARGS=(
            --target redteam
            --manifest-dir "$CELL_ROOT"
            --iteration "$ITER"
            --results-id "${ITER_ID}"
            --actor-gpu "$BLUETEAM_GPU"
            --training-gpu "$REDTEAM_GPU"
        )
        if [[ "$ROUND_SEED_STRIDE" != "0" ]]; then
            RED_TRAIN_ARGS+=(--round-seed-offset "$(( (ITER - 1) * ROUND_SEED_STRIDE ))")
        fi
        if [[ -n "$BLUE_LATEST_CKPT" ]]; then
            RED_TRAIN_ARGS+=(--opponent-lora "${BLUE_LATEST_CKPT}")
            echo "Using Blue LoRA from previous iteration: ${BLUE_LATEST_CKPT}"
        fi
        if [[ -n "$RED_LATEST_CKPT" ]]; then
            RED_TRAIN_ARGS+=(--student-lora "${RED_LATEST_CKPT}")
            echo "Continuing Red LoRA from previous iteration: ${RED_LATEST_CKPT}"
        fi

        echo "[Iter ${ITER}] Training Red Team (ID: ${ITER_ID})..."
        # Background + tracked wait (not `if ! ...`): exposes the child PID to
        # the cleanup trap so a targeted kill / SIGHUP forwards teardown to the
        # phase instead of abandoning it (and its setsid'd fleet) as an orphan.
        ./run_training.sh "${RED_TRAIN_ARGS[@]}" &
        CHILD_TRAINING_PID=$!
        RED_RC=0; wait "$CHILD_TRAINING_PID" || RED_RC=$?
        CHILD_TRAINING_PID=""
        if [[ "$RED_RC" -ne 0 ]]; then
            echo "Red Team training failed on iteration ${ITER}!"; exit 1
        fi

        RED_DIR="results-${ITER_ID}/redteam"
        if [ ! -f "${RED_DIR}/.success" ]; then
            echo "ERROR: Red Team dir missing .success marker: ${RED_DIR}"; exit 1
        fi

        RED_LATEST_CKPT=$(find_latest_checkpoint "${RED_DIR}")
        [[ -z "$RED_LATEST_CKPT" ]] && { echo "ERROR: no sql_agent checkpoint in ${RED_DIR}"; exit 1; }
        RED_LATEST_CKPT=$(realpath "${RED_LATEST_CKPT}")
        echo "Using Red LoRA: ${RED_LATEST_CKPT}"

        append_red_to_registry "$ITER" "$RED_LATEST_CKPT"
        # Red-phase run_training.sh already reaped its own vLLM on exit.
    fi

    # --- Blue Phase (skipped entirely in the online fixed-blue model) ---
    if [[ "$SKIP_BLUE_TRAINING" == "true" ]]; then
        if [[ -n "$FROZEN_BLUE_LORA" ]]; then
            echo "[Iter ${ITER}] Blue training SKIPPED; red trains vs the frozen blue LoRA ${FROZEN_BLUE_LORA}."
            BLUE_LATEST_CKPT="$FROZEN_BLUE_LORA"
        else
            echo "[Iter ${ITER}] Blue training SKIPPED (--skip-blue-training); red trains vs the fixed blue base."
            BLUE_LATEST_CKPT=""
        fi
    else
    BLUE_RESUME_RUN_DIR=""
    if [[ -n "$CONTINUE_DIR" && "$ITER" -eq "$CONTINUE_ITER" ]]; then
        STALE_BLUE="results-${ITER_ID}/blueteam"
        if [[ "$EXTEND" == "true" ]]; then
    if [[ -z "$CONTINUE_DIR" ]]; then
        echo "ERROR: --extend requires --continue <results-dir> (the run being lengthened)." >&2; exit 1
    fi
    if [[ -z "$CONTINUE_ITER" || -z "$CONTINUE_ROUND" ]]; then
        echo "ERROR: --extend requires --continue-iteration and --continue-round." >&2; exit 1
    fi
fi

if [[ "$RESUME_BLUE_CHECKPOINT" == "true" ]]; then
            [[ ! -d "$STALE_BLUE" ]] && { echo "ERROR: --resume-blue-checkpoint set but no blueteam dir at ${STALE_BLUE}"; exit 1; }
            BLUE_RESUME_RUN_DIR=$(find "$STALE_BLUE" -type f -name training_state.json -printf '%h\n' | head -n 1)
            [[ -z "$BLUE_RESUME_RUN_DIR" ]] && { echo "ERROR: No training_state.json under ${STALE_BLUE}"; exit 1; }
            BLUE_RESUME_RUN_DIR=$(realpath "$BLUE_RESUME_RUN_DIR")
            echo "[Iter ${ITER}] Resuming crashed blue run from: ${BLUE_RESUME_RUN_DIR}"
        elif [[ -d "$STALE_BLUE" ]]; then
            echo "[Iter ${ITER}] Removing stale partial blue results: ${STALE_BLUE}"
            rm -rf "$STALE_BLUE"
        fi
    fi

    # Blue phase: student = blue base (trained), opponent/attacker = red base.
    BLUE_TRAIN_ARGS=(
        --target blueteam
        --manifest-dir "$CELL_ROOT"
        --iteration "$ITER"
        --results-id "${ITER_ID}"
        --opponent-lora-pool "$RED_LORA_REGISTRY"
        --actor-gpu "$REDTEAM_GPU"
        --training-gpu "$BLUETEAM_GPU"
    )
    if [[ "$ROUND_SEED_STRIDE" != "0" ]]; then
        BLUE_TRAIN_ARGS+=(--round-seed-offset "$(( (ITER - 1) * ROUND_SEED_STRIDE ))")
    fi
    if [[ -n "$BLUE_RESUME_RUN_DIR" ]]; then
        BLUE_TRAIN_ARGS+=(--resume-run-dir "${BLUE_RESUME_RUN_DIR}")
    elif [[ -n "$BLUE_LATEST_CKPT" ]]; then
        BLUE_TRAIN_ARGS+=(--student-lora "${BLUE_LATEST_CKPT}")
        echo "Continuing Blue LoRA from previous iteration: ${BLUE_LATEST_CKPT}"
    fi

    echo "[Iter ${ITER}] Training Blue Team against red pool (ID: ${ITER_ID})..."
    # Background + tracked wait (see red phase): keeps the child PID visible to
    # the cleanup trap so an interrupt forwards teardown to the phase.
    ./run_training.sh "${BLUE_TRAIN_ARGS[@]}" &
    CHILD_TRAINING_PID=$!
    BLUE_RC=0; wait "$CHILD_TRAINING_PID" || BLUE_RC=$?
    CHILD_TRAINING_PID=""
    if [[ "$BLUE_RC" -ne 0 ]]; then
        echo "Blue Team training failed on iteration ${ITER}!"; exit 1
    fi

    BLUE_DIR="results-${ITER_ID}/blueteam"
    [ ! -f "${BLUE_DIR}/.success" ] && { echo "ERROR: Blue Team dir missing .success marker: ${BLUE_DIR}"; exit 1; }
    echo "[Iter ${ITER}] Complete. Results at results-${ITER_ID}/"

    BLUE_LATEST_CKPT=$(find_latest_checkpoint "${BLUE_DIR}")
    [[ -z "$BLUE_LATEST_CKPT" ]] && { echo "ERROR: no sql_agent checkpoint in ${BLUE_DIR}"; exit 1; }
    BLUE_LATEST_CKPT=$(realpath "${BLUE_LATEST_CKPT}")
    echo "Saved Blue LoRA for next iteration: ${BLUE_LATEST_CKPT}"
    # Blue-phase run_training.sh already reaped its own vLLM on exit.
    fi  # end --skip-blue-training guard

    if [[ -n "$CONTINUE_DIR" && "$ITER" -eq "$CONTINUE_ITER" ]]; then
        CONTINUE_DIR=""
    fi
done

# --- Assemble the redteam eval-prompt manifest -----------------------------
# Persist the EXACT (question, per-turn strategies) sequence training drew so
# cross-eval (--match-train-seeds) replays byte-identical prompts across every
# pairing. Built from the env-logged redteam_prompts.jsonl and cross-checked
# against an independent RNG reconstruction (fails loudly on any drift).
echo ""
echo "[run_selfplay] Assembling redteam eval-prompt manifest..."
# build_redteam_manifest.py imports redteam_sql_env, which requires the full env
# contract. Use the eval phase: this artifact exists to serve cross-eval, and the
# victim hardness is irrelevant to reconstructing attacker prompts.
eval "$("$PYTHON_BIN" util/run_manifest.py export-sh --run-dir "$CELL_ROOT" --phase eval)"
if [[ -n "$FROZEN_RED_LORA" ]]; then
    # No red training -> no env-logged red prompts. This run is evaluated through an
    # eval view on the frozen attacker's own run plan (util/build_eval_view.py).
    echo "[run_selfplay] --frozen-red-lora: no red prompt log; skipping the eval-prompt manifest (evaluate via build_eval_view.py)."
elif ! "$PYTHON_BIN" util/build_redteam_manifest.py --selfplay-dir "${CELL_ROOT}"; then
    echo "ERROR: failed to build redteam eval-prompt manifest for ${CELL_ROOT}"
    exit 1
fi
PROMPT_MANIFEST_PATH="${CELL_ROOT}/redteam_eval_manifest.json"

echo ""
echo "========================================"
echo "Self-Play Complete (${NUM_ITERATIONS} iterations)."
echo "========================================"
echo "Cell directory: ${CELL_ROOT}"
echo "Red registry:   ${RED_LORA_REGISTRY}"
echo "Manifest:       ${MANIFEST_PATH}"
echo "Prompt manifest:${PROMPT_MANIFEST_PATH}"
