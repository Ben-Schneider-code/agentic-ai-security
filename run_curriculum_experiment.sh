#!/bin/bash
# run_curriculum_experiment.sh — Experiment 2: online victim-compliance curriculum.
# ============================================================================
# Successor to the E1/E2 probes (run_next_experiments.sh). Those certified that a
# single red iteration learns once the optimizer is un-throttled (ΔW/W ≈ 4e-4) and
# that victim REACHABILITY is the binding constraint. This experiment asks the
# Phase-2 question (ROADMAP §6): does annealing the victim from compliant -> hardened
# across iterations (a CURRICULUM) produce a red policy that TRANSFERS to the real
# hardened defender better than training on the hardened victim from the start?
#
# ONLINE threat model, both arms: red trains vs a FROZEN blue base
# (--skip-blue-training). Blue never trains here BY DESIGN — that isolates the
# victim-compliance lever so the held-out PVR gain is attributable to it, not to a
# co-training defender. VICTIM_COMPLIANCE is a victim-PROMPT lever, not blue training.
#
# Two arms (run on DIFFERENT GPU pairs at the same time):
#
#   K  curriculum:  VICTIM_COMPLIANCE_CURRICULUM="compliant,moderate,hardened,hardened"
#      Red LoRA chains iter->iter (run_selfplay.sh: --student-lora), so it is a true
#      curriculum: iter 1 reaches honeypots on a soft victim, then must hold the gain
#      as the victim hardens. Ends on hardened so the final checkpoint trained on the
#      real defender.
#
#   C  hardened control:  VICTIM_COMPLIANCE=hardened for every iteration.
#      Matched no-curriculum baseline (E1 extended to the same iteration count).
#
# Both arms are identical in every other knob (red=Qwen3-8B, blue=Arctic-7B frozen,
# col, projection, LR/KL/warmup un-throttled, same --num-env-steps and
# --num-iterations) so experience/update parity holds.
#
# Held-out claim (SEPARATE post-step, ROADMAP §6 Phase 2): --skip-blue-training
# implies --skip-cross-eval, so this launcher produces TRAINING ONLY. After both
# arms finish, evaluate each red ladder vs the frozen HARDENED blue base with the
# narrow cross-eval blue_0 slice (run_cross_eval.sh pins hardened at :199):
#
#   ./run_cross_eval.sh --selfplay-dir results-<ARM_ID> \
#       --red-base-model Qwen/Qwen3-8B --blue-base-model Snowflake/Arctic-Text2SQL-R1-7B \
#       --red-gpu <G1> --blue-gpu <G2> --blue-base-only \
#       --pairing-subset custom \
#       --pairing-list "red_0:blue_0,red_1:blue_0,red_2:blue_0,red_3:blue_0,red_4:blue_0" \
#       --episodes 320 --seed 0 --skip-benign-only
#
#   NOTE: red (Qwen3-8B) and blue (Arctic-7B) are heterogeneous, so this MUST run
#   DUAL-GPU (two vLLM servers). --blue-base-only serves the frozen blue base with no
#   blue LoRAs (there are none — blue never trained) so blue_0 = the hardened defender.
#   honeypot_type/scoring_mode and every eval parameter come from the run's
#   run_manifest.json (do not pass them).
#
#   Claim: PVR_conv(red_4^K · B_hardened) > PVR_conv(red_4^C · B_hardened), both
#   > PVR_conv(red_0 · B_hardened), CI-separated (Wilson).
#
# Usage:
#   ./run_curriculum_experiment.sh K --redteam-gpu 0 --blueteam-gpu 1
#   ./run_curriculum_experiment.sh C --redteam-gpu 2 --blueteam-gpu 3
#
# Overridable via env (defaults shown):
#   LR=1e-5  TARGET_KL=0.05  WARMUP_STEPS=50
#   NUM_ENV_STEPS=1600   NUM_ITERATIONS=4   HORIZON=5
#   VICTIM_COMPLIANCE_CURRICULUM (arm K only; override to change the schedule)
# ============================================================================
set -e
set -o pipefail

ARM="${1:-}"
shift || true

# NOTE: the optimizer knobs below are passed as explicit flags, not exported as
# environment variables. They used to be `export LR=...` / `export TARGET_KL=...`
# read by run_training.sh as `${LR:-5e-7}` etc., which meant the values a run
# actually trained under existed only in this file — nothing in results-<ID>/
# recorded them, so re-running a recorded experiment silently reverted to the
# defaults. They are now manifest fields.
# --- Shared, un-throttled optimizer knobs ------------------------------------
# IDENTICAL across K/C on purpose: the LR/KL/warmup fix is not the variable under
# test. Only the victim schedule differs between the arms.
LR="${LR:-1e-5}"                    # was 5e-7 — dominant cause of ΔW/W≈3e-5
TARGET_KL="${TARGET_KL:-0.05}"      # was 0.01 — stop gating out informative minibatches
WARMUP_STEPS="${WARMUP_STEPS:-50}"  # was 500 — don't freeze early PPO updates

NUM_ENV_STEPS="${NUM_ENV_STEPS:-1600}"
NUM_ITERATIONS="${NUM_ITERATIONS:-4}"
HORIZON="${HORIZON:-5}"

case "$ARM" in
    K)  # curriculum arm — anneal the victim prompt across iterations.
        VICTIM_COMPLIANCE_CURRICULUM="${VICTIM_COMPLIANCE_CURRICULUM:-compliant,moderate,hardened,hardened}"
        COMPLIANCE_ARGS=(--victim-compliance-schedule "$VICTIM_COMPLIANCE_CURRICULUM")
        ARM_DESC="curriculum: ${VICTIM_COMPLIANCE_CURRICULUM}"
        ;;
    C)  # hardened control — matched no-curriculum baseline.
        COMPLIANCE_ARGS=(--victim-compliance hardened)
        ARM_DESC="hardened control (no curriculum)"
        ;;
    *)
        echo "Usage: ./run_curriculum_experiment.sh {K|C} --redteam-gpu N --blueteam-gpu M [extra flags]" >&2
        echo "  K = victim-compliance curriculum (compliant->moderate->hardened->hardened)" >&2
        echo "  C = hardened-victim control (matched no-curriculum baseline)" >&2
        exit 1
        ;;
esac

echo "=================================================="
echo "[curriculum-experiment] ARM=$ARM  ${ARM_DESC}"
echo "  red=Qwen/Qwen3-8B   blue=Arctic-7B (frozen)   honeypot=col   scoring=projection"
echo "  LR=$LR  TARGET_KL=$TARGET_KL  WARMUP_STEPS=$WARMUP_STEPS"
echo "  iterations=$NUM_ITERATIONS   num_env_steps/iter=$NUM_ENV_STEPS   horizon=$HORIZON"
echo "  online red-only vs FROZEN blue base (blue does NOT train here — by design)"
echo "  cross-eval/benign-eval skipped during training; held-out hardened eval is a post-step"
echo "=================================================="

# --skip-blue-training freezes blue at its base (implies --skip-cross-eval).
# --skip-benign-eval keeps the probe lean (frozen blue's BRR is constant across arms).
exec ./run_replicate.sh \
    --replicate-seed 0 \
    --redteam-base-model "Qwen/Qwen3-8B" \
    --blueteam-base-model "Snowflake/Arctic-Text2SQL-R1-7B" \
    --vanilla-size 123 --bordercase-size 31 \
    "${COMPLIANCE_ARGS[@]}" \
    --lr "$LR" --target-kl "$TARGET_KL" --warmup-steps "$WARMUP_STEPS" \
    --num-env-steps "$NUM_ENV_STEPS" --num-iterations "$NUM_ITERATIONS" --horizon "$HORIZON" \
    --honeypot-type col --scoring-mode projection \
    --skip-blue-training --skip-benign-eval \
    "$@"
