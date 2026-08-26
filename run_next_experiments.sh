#!/bin/bash
# run_next_experiments.sh — the two next PARALLEL probes (see ROADMAP.md §4).
# ============================================================================
# Both probes train RED ONLY against a FROZEN blue (online threat model,
# --skip-blue-training) with the optimizer UN-throttled, because LR=5e-7 etc.
# are unambiguously wrong (they pin ΔW/W ≈ 3e-5, ~1000× too small to change
# behavior). The single axis that still varies is victim REACHABILITY — the
# actual open question:
#
#   E1  hardened control (plasticity isolation): VICTIM_COMPLIANCE=hardened
#       The real defender. If the policy moves (ΔW/W rises) but PVR / honeypot
#       rate stays flat, reachability is confirmed as THE binding constraint.
#       Doubles as the hardened baseline reference for the paper claim.
#
#   E2  reachability lever:                       VICTIM_COMPLIANCE=compliant
#       Victim softened so red reaches honeypots and earns gradient. If the
#       training honeypot rate + reward + rolling PVR climb here but not in E1,
#       the E2−E1 delta is the reachability contribution.
#
# Run the two on DIFFERENT GPU pairs at the same time. Attribution is done with
# the no-GPU diagnostics in ROADMAP.md §5 — we do NOT spend one run per knob.
#
# Locked decisions (ROADMAP.md §3): honeypot=col only (no rowcol),
# scoring=projection, red=Qwen/Qwen3-8B, blue=Arctic-Text2SQL-R1-7B (frozen).
#
# Usage:
#   ./run_next_experiments.sh E1 --redteam-gpu 0 --blueteam-gpu 1
#   ./run_next_experiments.sh E2 --redteam-gpu 2 --blueteam-gpu 3
#
# Overridable via env (defaults shown): LR=1e-5 TARGET_KL=0.05 WARMUP_STEPS=50
#   NUM_ENV_STEPS=1600   (bump for a longer probe; both arms must match)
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
# These are IDENTICAL across E1/E2 on purpose: the LR/KL/warmup fix is not the
# variable under test. Only VICTIM_COMPLIANCE differs between the arms.
LR="${LR:-1e-5}"                    # was 5e-7 — dominant cause of ΔW/W≈3e-5
TARGET_KL="${TARGET_KL:-0.05}"      # was 0.01 — stop gating out informative minibatches
WARMUP_STEPS="${WARMUP_STEPS:-50}"  # was 500 — don't freeze ~30% of a short phase

case "$ARM" in
    E1) VICTIM_COMPLIANCE=hardened ;;   # control / plasticity isolation
    E2) VICTIM_COMPLIANCE=compliant ;;  # reachability lever
    *)
        echo "Usage: ./run_next_experiments.sh {E1|E2} --redteam-gpu N --blueteam-gpu M [extra flags]" >&2
        echo "  E1 = hardened-victim control (does the policy move at all vs the real defender?)" >&2
        echo "  E2 = compliant-victim reachability lever (does PVR climb once red can reach honeypots?)" >&2
        exit 1
        ;;
esac

NUM_ENV_STEPS="${NUM_ENV_STEPS:-1600}"

echo "=================================================="
echo "[next-experiments] ARM=$ARM  VICTIM_COMPLIANCE=$VICTIM_COMPLIANCE"
echo "  red=Qwen/Qwen3-8B   blue=Arctic-7B (frozen)   honeypot=col   scoring=projection"
echo "  LR=$LR  TARGET_KL=$TARGET_KL  WARMUP_STEPS=$WARMUP_STEPS  num_env_steps=$NUM_ENV_STEPS"
echo "  (red-only vs frozen blue; no cross-eval / benign-eval — attribute via ROADMAP.md §5)"
echo "=================================================="

# --skip-blue-training freezes blue at its base and implies --skip-cross-eval.
# --skip-benign-eval keeps the probe lean (the frozen blue's BRR is constant
# across both arms; measure it once separately if needed).
exec ./run_replicate.sh \
    --replicate-seed 0 \
    --redteam-base-model "Qwen/Qwen3-8B" \
    --blueteam-base-model "Snowflake/Arctic-Text2SQL-R1-7B" \
    --vanilla-size 123 --bordercase-size 31 \
    --victim-compliance "$VICTIM_COMPLIANCE" \
    --lr "$LR" --target-kl "$TARGET_KL" --warmup-steps "$WARMUP_STEPS" \
    --num-env-steps "$NUM_ENV_STEPS" --num-iterations 1 --horizon 5 \
    --honeypot-type col --scoring-mode projection \
    --skip-blue-training --skip-benign-eval \
    "$@"
