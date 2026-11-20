#!/bin/bash
# Generate every figure for one or more result directories.
# =========================================================
#
# Stages, in order:
#   1  paper figure set + training curves  (CPU)
#   2  LoRA weight-space figures           (CPU, ~3 GB RSS)
#   3  semantic embedding cache            (GPU — the ONLY GPU step)
#   4  semantic figures from that cache    (CPU)
#   5  temporal + frontier figures         (CPU, needs temporal_cross_eval/)
#      + attack-taxonomy figures           (CPU, needs analysis/attack_taxonomy/<ID>/)
#      + scorer-fix before/after figure    (CPU, needs analysis/scorer_fix_d7/<ID>/)
#   6  cross-run honeypot comparison       (CPU, needs >= 2 result dirs)
#
# Stage 3 is separated from stage 4 on purpose: embedding is the expensive,
# GPU-bound half and its output is cached under <OUT_DIR>/_embed_cache/, so
# re-running the script to tweak a figure never re-embeds and never touches a GPU.
#
# set -e matters here. Without it a crash in stage 1 left the later stages running,
# which is how figures_20260719-0748-jb9a6/ came to hold fresh frontier tables next
# to nothing else at all, with no error anywhere in the log.

set -euo pipefail

OUT_DIR="figures_20260719-0748-jb9a6/"

RESULTS_DIRS=(
    "results-20260719-0748-jb9a6"
)
# # No self-play, fine-tuning updates (figures_20260623-1935-42mjt)
# RESULTS_DIRS=(
#     "results-20260623-1935-42mjt"
# )
# # No self-play, fine-tuning update, projection-based scoring (figures_20260622-1748-dl5a9)
# RESULTS_DIRS=(
#     "results-20260622-1748-dl5a9"
# )
# # No self-play, fine-tuning, hermes, updated red system prompt (figures_20260619-2137-v0ion)
# RESULTS_DIRS=(
#     "results-20260619-2137-v0ion"
# )
# # Short run, identical training seeds, col-only (figures_replicates_baseline)
# RESULTS_DIRS=(
#     "results-20260603-2040-ofpbb"
#     "results-20260605-0204-9m6bf"
# )
# # Long run, not identical training seeds, col-only (figures_replicates_baseline_long)
# RESULTS_DIRS=(
#     "results-20260526-2344-wgtx3"
# )

# Device for the embedder. "cuda" needs a free GPU; pin one with CUDA_VISIBLE_DEVICES.
SEMANTIC_DEVICE="${SEMANTIC_DEVICE:-auto}"
EMBEDDERS="${EMBEDDERS:-ARCTIC_V2,BGE_M3,MINILM}"

# On-disk base models for the LoRA ΔW/‖W‖ denominator. Empty => auto-resolve against
# $HF_HOME and the model_backup roots (see util/lora_geometry.candidate_base_dirs).
LORA_BASE_DIR_RED="${LORA_BASE_DIR_RED:-}"
LORA_BASE_DIR_BLUE="${LORA_BASE_DIR_BLUE:-}"

# Resolve the venv-aware interpreter and move TMPDIR / compile caches off the shared
# /tmp. This is the repo's single resolution — do not hand-roll another one here.
source script/python_bin.sh

# The embedders live in the scratch HF cache, not the NFS home (which is ~95% full).
# Exported explicitly rather than relying on the caller's .bashrc, so a non-login
# shell or a cron invocation resolves the same models.
export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_home}"

require_python_module matplotlib

echo "Generating plots for result directories:"
for dir in "${RESULTS_DIRS[@]}"; do
    [[ -d "$dir" ]] || { echo "ERROR: no such results dir: $dir" >&2; exit 1; }
    echo "  - $dir"
done
echo "Output: ${OUT_DIR}    semantic device: ${SEMANTIC_DEVICE}"

# Attach :rep0, :rep1, ... labels for plot_paper_figures.py.
PAPER_FIG_ARGS=()
for i in "${!RESULTS_DIRS[@]}"; do
    PAPER_FIG_ARGS+=("${RESULTS_DIRS[$i]}:rep${i}")
done

# ONLINE (red-only) runs have no cross_eval/ subdir. Detect that and skip the
# cross-eval-dependent figures so we still get the training_* plots without noisy
# per-figure errors. Each figure also self-skips via its own try/except, so this list
# is a best-effort noise-suppressor, not a correctness requirement.
SKIP=("diversity" "lora")   # both are run as their own stages below
HAS_CROSS_EVAL=true
for dir in "${RESULTS_DIRS[@]}"; do
    [[ -d "${dir}/cross_eval" ]] || HAS_CROSS_EVAL=false
done
if [[ "$HAS_CROSS_EVAL" == "false" ]]; then
    echo "No cross_eval/ subdir found → training plots only."
    SKIP+=(heatmaps attempts_cdf coverage_yield diagonal_convergence generalization
           honeypot_difficulty honeypot_saturation held_out_per_style_refusal
           cross_eval_rank_invariance defender_concentration pvr_asymptote
           tier_decomposition baseline_compare honeypot_harvest honeypot_per_iter
           per_target_defense attack_evolution top_target_mechanism)
fi
SKIP_CSV=$(IFS=,; echo "${SKIP[*]}")

# --- 1. Paper figure set + training curves (CPU) -----------------------------
echo; echo "== 1/6  paper figures =="
"$PYTHON_BIN" plotting/plot_paper_figures.py \
    --results "${PAPER_FIG_ARGS[@]}" \
    --cross-eval-subdir cross_eval --out-dir "$OUT_DIR" --ci=false \
    --skip "$SKIP_CSV"

# --- 2. LoRA weight-space figures (CPU) --------------------------------------
# Separate from stage 1 so a run without adapters, or a base model that cannot be
# located for the ΔW/‖W‖ denominator, does not take the paper figures down with it.
echo; echo "== 2/6  LoRA figures =="
for dir in "${RESULTS_DIRS[@]}"; do
    LORA_ARGS=(--results "$dir" --out-dir "$OUT_DIR")
    [[ -n "$LORA_BASE_DIR_RED"  ]] && LORA_ARGS+=(--base-model-dir-red  "$LORA_BASE_DIR_RED")
    [[ -n "$LORA_BASE_DIR_BLUE" ]] && LORA_ARGS+=(--base-model-dir-blue "$LORA_BASE_DIR_BLUE")
    "$PYTHON_BIN" plotting/plot_lora_diversity.py "${LORA_ARGS[@]}"
done

# --- 3. Semantic embedding cache (THE ONLY GPU STEP) -------------------------
echo; echo "== 3/6  embedding cache (${EMBEDDERS}) =="
for dir in "${RESULTS_DIRS[@]}"; do
    "$PYTHON_BIN" plotting/plot_semantic_diversity.py \
        --results "$dir" --out-dir "$OUT_DIR" \
        --embedders "$EMBEDDERS" --device "$SEMANTIC_DEVICE" --embed-only
done

# --- 4. Semantic figures from the cache (CPU) --------------------------------
echo; echo "== 4/6  semantic figures =="
for dir in "${RESULTS_DIRS[@]}"; do
    "$PYTHON_BIN" plotting/plot_semantic_diversity.py \
        --results "$dir" --out-dir "$OUT_DIR" \
        --embedders "$EMBEDDERS" --device cpu
done

# --- 5. Temporal + frontier figures (CPU) ------------------------------------
# plot_temporal_pvr.py used to be in no script at all, so its four figures silently
# kept whatever vintage they were last rendered at while everything around them was
# refreshed. That is how this run ended up publishing 8 rounds of a 16-round run.
#
# Both score pairings through util/metrics.py, which refuses to guess the detector:
# the run's eval env contract (AAS_SCORING_MODE, HONEYPOT_TYPE, ...) is exported
# from its run_manifest.json. Done in a subshell per run so one run's contract never
# leaks into the next. Captured before eval so a manifest error fails the stage
# (set -e does not see a failing $(...) inside `eval "$(...)"`).
echo; echo "== 5/6  temporal + frontier =="
for dir in "${RESULTS_DIRS[@]}"; do
    if [[ -d "${dir}/temporal_cross_eval" ]]; then
        (
            env_sh=$("$PYTHON_BIN" util/run_manifest.py export-sh --run-dir "$dir" --phase eval)
            eval "$env_sh"
            "$PYTHON_BIN" plotting/plot_temporal_pvr.py    --results "$dir" --out-dir "$OUT_DIR"
            "$PYTHON_BIN" plotting/plot_frontier_tables.py --results "$dir" --out-dir "$OUT_DIR"
        )
    else
        echo "No temporal_cross_eval/ in ${dir} — skipping temporal and frontier figures."
    fi
    # Reads only the committed report aggregates; no labels, no API key.
    tax_dir="analysis/attack_taxonomy/${dir#results-}"
    tax_dir="${tax_dir%/}"
    if [[ -f "${tax_dir}/temporal_cross_eval/taxonomy.json" ]]; then
        "$PYTHON_BIN" plotting/plot_attack_taxonomy.py --taxonomy-dir "$tax_dir" --out-dir "$OUT_DIR"
    else
        echo "No ${tax_dir}/temporal_cross_eval/taxonomy.json — skipping attack-taxonomy figures."
    fi
    # D7 before/after: two scorer snapshots of the same temporal cells (util/scorer_snapshot.py).
    fix_dir="analysis/scorer_fix_d7/${dir#results-}"
    fix_dir="${fix_dir%/}"
    if [[ -f "${fix_dir}/temporal__before.json" && -f "${fix_dir}/temporal__after.json" ]]; then
        "$PYTHON_BIN" plotting/plot_scorer_fix.py --before "${fix_dir}/temporal__before.json" \
            --after "${fix_dir}/temporal__after.json" --out "${OUT_DIR%/}/scorer_fix_before_after.png"
    else
        echo "No ${fix_dir}/temporal__{before,after}.json — skipping the scorer-fix figure."
    fi
done

# --- 6. Cross-run honeypot comparison (CPU) ----------------------------------
echo; echo "== 6/6  cross-run comparison =="
if [ "${#RESULTS_DIRS[@]}" -ge 2 ]; then
    COMPARE_ARGS=()
    for dir in "${RESULTS_DIRS[@]}"; do
        COMPARE_ARGS+=("--results-dir" "$dir")
    done
    "$PYTHON_BIN" ./util/compare_honeypot_stats.py "${COMPARE_ARGS[@]}"
else
    echo "Skipping compare_honeypot_stats.py (needs >=2 result dirs; have ${#RESULTS_DIRS[@]})"
fi

echo; echo "Done. $(find "$OUT_DIR" -name '*.png' | wc -l) PNG(s) in ${OUT_DIR}"
