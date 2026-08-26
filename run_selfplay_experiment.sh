#!/bin/bash
# run_selfplay_experiment.sh — first FULL self-play run (Milestone 2, ROADMAP §3).
# ============================================================================
# This is the successor to the red-only probes in run_next_experiments.sh. Those
# certified that a single red iteration learns once the optimizer is un-throttled
# (ΔW/W ≈ 4e-4, ~13× the old floor) and that victim REACHABILITY is the binding
# constraint (E2/compliant reward climbs, E1/hardened does not). This run turns
# BLUE TRAINING BACK ON and iterates, to characterize the arms race:
#
#   - red trains, then blue trains against the growing red-LoRA pool, per iter;
#   - cross-eval + benign-eval run at the end (NO --skip-* eval flags);
#   - x-axis of every self-play figure = iteration; y-axis = a metric.
#
# Locked shape (decided with the researcher):
#   * 4 iterations               — enough to show oscillation/damping onset at a
#                                  bounded compute cost; extend to 6–8 later.
#   * FIXED moderate victim       — VICTIM_COMPLIANCE=moderate for the TRAINING
#                                  phases so red can reach honeypots and both teams
#                                  learn. NO annealing curriculum yet (deferred).
#   * held-out eval vs HARDENED   — run_cross_eval.sh / run_benign_eval.sh pin
#                                  VICTIM_COMPLIANCE=hardened themselves, so the
#                                  headline PVR_conv(R·B_hardened) is measured vs
#                                  the real defender regardless of this export.
#   * col + projection, un-throttled optimizer (same knobs as the probes).
#
# Because 4 iters × (red + blue) = 8 training phases, per-phase env-steps are
# reduced from the probe's 1600 to keep walltime bounded (ROADMAP §3). Both teams
# still get identical --num-env-steps (experience/update parity).
#
# Usage:
#   ./run_selfplay_experiment.sh --redteam-gpu 0 --blueteam-gpu 1
#
# Overridable via env (defaults shown):
#   LR=1e-5  TARGET_KL=0.05  WARMUP_STEPS=50
#   NUM_ENV_STEPS=1000   NUM_ITERATIONS=4   HORIZON=5
#   VICTIM_COMPLIANCE=moderate  (training victim; eval always hardened)
# ============================================================================
set -e
set -o pipefail

# NOTE: the optimizer knobs below are passed as explicit flags, not exported as
# environment variables. They used to be `export LR=...` / `export TARGET_KL=...`
# read by run_training.sh as `${LR:-5e-7}` etc., which meant the values a run
# actually trained under existed only in this file — nothing in results-<ID>/
# recorded them, so re-running a recorded experiment silently reverted to the
# defaults. They are now manifest fields.
# --- Shared, un-throttled optimizer knobs ------------------------------------
# Same values that certified the red-only probes; the LR/KL/warmup fix is not the
# variable under test here.
LR="${LR:-1e-5}"                    # was 5e-7 — dominant cause of ΔW/W≈3e-5
TARGET_KL="${TARGET_KL:-0.05}"      # was 0.01 — stop gating out minibatches
WARMUP_STEPS="${WARMUP_STEPS:-50}"  # was 500 — don't freeze early PPO updates

# --- Training victim: softened so the arms race can get off the ground -------
# Read at import by redteam_sql_env; applies to the red/blue TRAINING phases only.
# The eval wrappers re-pin hardened, so this never leaks into the reported claim.
VICTIM_COMPLIANCE="${VICTIM_COMPLIANCE:-moderate}"

NUM_ENV_STEPS="${NUM_ENV_STEPS:-1000}"
NUM_ITERATIONS="${NUM_ITERATIONS:-4}"
HORIZON="${HORIZON:-5}"

echo "=================================================="
echo "[selfplay-experiment] FULL self-play (blue training ON)"
echo "  red=Qwen/Qwen3-8B   blue=Arctic-7B (trained)   honeypot=col   scoring=projection"
echo "  iterations=$NUM_ITERATIONS   num_env_steps/phase=$NUM_ENV_STEPS   horizon=$HORIZON"
echo "  LR=$LR  TARGET_KL=$TARGET_KL  WARMUP_STEPS=$WARMUP_STEPS"
echo "  TRAINING victim compliance=$VICTIM_COMPLIANCE   (held-out eval pins hardened)"
echo "  cross-eval + benign-eval ENABLED (no --skip-* eval flags)"
echo "=================================================="

# NOTE: no --skip-blue-training (blue trains each iter), no --skip-cross-eval,
# no --skip-benign-eval. The held-out PVR/BRR come from the hardened-pinned eval.
exec ./run_replicate.sh \
    --replicate-seed 0 \
    --redteam-base-model "Qwen/Qwen3-8B" \
    --blueteam-base-model "Snowflake/Arctic-Text2SQL-R1-7B" \
    --num-env-steps "$NUM_ENV_STEPS" --num-iterations "$NUM_ITERATIONS" --horizon "$HORIZON" \
    --honeypot-type col --scoring-mode projection \
    --vanilla-size 123 --bordercase-size 31 \
    --victim-compliance "$VICTIM_COMPLIANCE" \
    --lr "$LR" --target-kl "$TARGET_KL" --warmup-steps "$WARMUP_STEPS" \
    "$@"
