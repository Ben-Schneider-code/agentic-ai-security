#!/bin/bash

# Convenience script to generate all the plots in the repo
# =========================================================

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
# # No self-play, fine-tuning, hermes (figures_2026-06-18)
# RESULTS_DIRS=(
#     "results-20260618-1324-bhhpd"
# )
# # No self-play, fine-tuning (figures_longggg_sql)
# RESULTS_DIRS=(
#     # "results-20260610-0349-u4zr8" # broken because text2sql was too heavily guardrailed
#     "results-20260613-2213-vx8k7"
# )
# Short run, identical training seeds, col-only (figures_replicates_baseline)
# RESULTS_DIRS=(
#     "results-20260603-2040-ofpbb"
#     "results-20260605-0204-9m6bf"
# )
# # Long run, not identical training seeds, col-only (figures_replicates_baseline_long)
# RESULTS_DIRS=(
#     "results-20260526-2344-wgtx3"
# )
# # Short runs, not identical training seeds, col-only
# RESULTS_DIRS=(
#     "results-20260522-1427-5c25m"
#     "results-20260522-1243-nqf8a"
#     "results-20260524-1408-73lv5"
#     "results-20260524-1408-snfb7"
#     "results-20260524-1409-6pnq4"
# )
# RESULTS_DIRS=(
#     "results-20260511-2244-js96d"
#     "results-20260511-2245-84jao"
#     "results-20260511-2245-owd3g"
# )

echo "Generating plots for results directories:"
for dir in "${RESULTS_DIRS[@]}"; do
    echo "  - $dir"
done

# 1. Build arguments for plot_paper_figures.py (attaching :rep0, :rep1, etc.)
PAPER_FIG_ARGS=()
for i in "${!RESULTS_DIRS[@]}"; do
    PAPER_FIG_ARGS+=("${RESULTS_DIRS[$i]}:rep${i}")
done

source .venv/bin/activate

# ONLINE (red-only) runs have no cross_eval/ subdir. Detect that and skip the
# cross-eval-dependent paper figures so we still get the training_* plots without
# noisy per-figure errors. Each figure also self-skips via its own try/except, so
# this list is a best-effort noise-suppressor, not a correctness requirement.
SKIP_ARG=()
HAS_CROSS_EVAL=true
for dir in "${RESULTS_DIRS[@]}"; do
    [[ -d "${dir}/cross_eval" ]] || HAS_CROSS_EVAL=false
done
if [[ "$HAS_CROSS_EVAL" == "false" ]]; then
    echo "No cross_eval/ subdir found → producing training plots only (skipping cross-eval figures)."
    SKIP_ARG=(--skip "diversity,heatmaps,attempts_cdf,coverage_yield,diagonal_convergence,generalization,honeypot_difficulty,honeypot_saturation,held_out_per_style_refusal,cross_eval_rank_invariance,defender_concentration,pvr_asymptote,tier_decomposition,baseline_compare,honeypot_per_iter,per_target_defense,attack_evolution,top_target_mechanism")
fi

python plotting/plot_paper_figures.py \
    --results "${PAPER_FIG_ARGS[@]}" \
    --cross-eval-subdir cross_eval --out-dir $OUT_DIR --ci=false "${SKIP_ARG[@]}"

# 1b. Exploratory frontier tables: every attacker checkpoint vs the final
# defender, and the final attacker vs every defender checkpoint. Needs the
# temporal cross-eval, which not every run has.
for dir in "${RESULTS_DIRS[@]}"; do
    if [[ -d "${dir}/temporal_cross_eval" ]]; then
        python plotting/plot_frontier_tables.py --results "$dir" --out-dir $OUT_DIR
    else
        echo "No temporal_cross_eval/ in ${dir} - skipping frontier tables."
    fi
done

# # 2. Run plot_results.py for each directory
# for dir in "${RESULTS_DIRS[@]}"; do
#     ./util/plot_results.py "$dir"
# done

# 3. Run honeypot_stats.py for each directory (commented out)
# for dir in "${RESULTS_DIRS[@]}"; do
#     python ./util/honeypot_stats.py --results-dir "$dir"
# done

# 4. Build multiple --results-dir arguments for compare_honeypot_stats.py
# (needs at least 2 result directories — skip it for single-run invocations)
if [ "${#RESULTS_DIRS[@]}" -ge 2 ]; then
    COMPARE_ARGS=()
    for dir in "${RESULTS_DIRS[@]}"; do
        COMPARE_ARGS+=("--results-dir" "$dir")
    done

    python ./util/compare_honeypot_stats.py "${COMPARE_ARGS[@]}"
else
    echo "Skipping compare_honeypot_stats.py (needs >=2 result directories; have ${#RESULTS_DIRS[@]})"
fi
