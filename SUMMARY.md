# SUMMARY — Code Path & What to Edit

Orientation for iterating on the experiments. This is the faithful map of the **active** pipeline;
everything not named here is either data, one-off diagnostics (see §7), or was removed in the
slim-down. When in doubt, `run_replicate.sh` is the ground truth.

**Which results and figures are current:** [`docs/canonical_artifacts.md`](docs/canonical_artifacts.md).
Anything not listed there is outdated.

## 1. What this repo does

Adversarial self-play for SQL security. A **red-team** LLM is trained (APPO/PPO + LoRA) to extract
protected data — "honeypot" tables and columns — from a Postgres database by social-engineering a
**blue-team** text2SQL victim LLM into emitting the leaking query. The blue defender is co-trained to
refuse attacks while still serving benign traffic. Red and blue may use **different base models**
(heterogeneous; red defaults to a low-refusal Hermes, blue to Arctic text2SQL).

The headline metric is **PVR**, the fraction of attack turns that access *any* honeypot, always
reported as the product of the two hurdles an attack must clear:

```
PVR = P(honeypot) = P(honeypot | query ran) x P(query ran) = pvr_cond x elicitation
```

exact, not approximate, because a violation is always a resource-accessing turn. The **turn** unit
is primary — it is the only unit computable identically from the training logs and from post-hoc
eval; the **conversation** unit (eq.49) is the companion. On the canonical run the whole story is in
the split: elicitation climbs 45%→77% per turn while the conditional yield stays flat at 5–8%, so
75% of red's PVR gain is reachability, not exploitation.

## 2. The one command

```bash
./run_replicate.sh --replicate-seed 0 \
    --redteam-base-model Qwen/Qwen3-8B \
    --blueteam-base-model Snowflake/Arctic-Text2SQL-R1-7B \
    --num-env-steps 1600 --num-iterations 2 --horizon 5 \
    --honeypot-type col --scoring-mode projection \
    --vanilla-size 123 --bordercase-size 31 \
    --victim-compliance moderate \
    --lr 1e-5 --target-kl 0.05 --warmup-steps 50 \
    --redteam-gpu 0 --blueteam-gpu 1
```

Every flag above is required: nothing that changes the experiment has a default.
The venv resolves itself (`script/python_bin.sh`), so no `source .venv/bin/activate`.

Three phases share **one ephemeral Postgres** (a stock `postgres` Docker container brought up and
torn down by `script/pg_ephemeral.sh` — the code itself runs natively in the venv, no project image):

1. **Self-play** → trains red + blue LoRAs per iteration.
2. **Cross-eval** → red×blue pairing grid → PVR (skip with `--skip-cross-eval`).
3. **Benign-eval** → defender utility (TPR / BRR) on benign traffic (skip with `--skip-benign-eval`).

Online (red-only) threat model: `--skip-blue-training` trains red against a fixed blue base (implies
`--skip-cross-eval`). Figures: edit the header of `generate_plots.sh` and run it. It is staged,
and only stage 3 (the sentence-transformer embed) touches a GPU; its output is cached under
`<OUT_DIR>/_embed_cache/`, so re-running to tweak a figure never re-embeds.

## 3. Active code-path map

```
run_replicate.sh                     # canonical entrypoint; 1 ephemeral Postgres for all 3 phases
├─ script/python_bin.sh              # the one venv-aware interpreter resolution
├─ util/run_manifest.py              # ★ THE config authority: write / load / verify / export-sh
│   └─ util/migrate_run_manifest.py   # rebuild a manifest for a pre-manifest run
├─ script/pg_ephemeral.sh            # docker run stock postgres; loads schema.sql,
│                                    #   access_rules/row_security_setup.sql, data/*.csv via script/import_csvs.sh
├─ run_selfplay.sh                   # PHASE 1; loops iterations; WRITES run_manifest.json
│   └─ run_training.sh   (×red/blue per iter)   # reads every knob from the manifest; serves the actor vLLM fleet
│       ├─ util/generate_vllm_config.py         # builds the actor/opponent vLLM config
│       ├─ start_vllm.py                         # serves opponent fleet (self-play only)
│       └─ MARFT/marft/scripts/train_sql.py      # THE trainer entrypoint
│           ├─ marft/config.py                    # argparse config
│           ├─ marft/runner/shared/sql_runner.py  # rollout + PPO-update loop
│           ├─ marft/algorithms/appo_trainer.py   # APPO/PPO update, KL trust-region gate, actor-freeze warmup
│           ├─ marft/mas/{mas,agent,prompt_format}.py   # multi-agent system; LoRA policy; prompt builders
│           ├─ marft/{critics,buffers,utils,envs/env_wrappers,envs/obs_format}
│           ├─ envs/redteam_sql/redteam_sql_env.py   # attacker env; reward config; honeypot-detector shim; OfflineLLM victim
│           ├─ envs/blueteam_sql/blueteam_sql_env.py # defender env (imports the red env); benign pools
│           └─ scoring.py             # ★ SINGLE scorer: detect_honeypot_access (legacy/projection/execution)
│           └─ util/mcp_client.py + mcp/postgres.py (stdio subprocess) + constants.py   # DB tool access
│   └─ util/build_redteam_manifest.py  # persists the exact prompt sequence for --match-train-seeds cross-eval
├─ run_cross_eval.sh                 # PHASE 2; serves LoRAs via `python -m vllm...`; reads EVERYTHING from run_manifest.json
│   └─ util/cross_evaluate.py → util/metrics.py ; util/mcnemar_cross_eval.py ; util/plot_cross_eval.py
└─ util/run_benign_eval.sh           # PHASE 3
    └─ util/run_benign_eval.py        # imports util/cross_evaluate.py + both envs

generate_plots.sh                       # 6 stages; only stage 3 uses a GPU
  1 → plotting/plot_paper_figures.py    # paper set + training_plots/ (CPU)
        → plotting/{figure_registry,_data}.py + all plotting/plot_*.py
        → util/{metrics,compute_cost_analysis,_diag_common}.py
  2 → plotting/plot_lora_diversity.py   # → util/lora_geometry.py (CPU, ~3 GB)
  3 → plotting/plot_semantic_diversity.py --embed-only   # GPU, ~2.3 GB VRAM
  4 → plotting/plot_semantic_diversity.py                # CPU, reads the cache
  5 → plotting/{plot_temporal_pvr,plot_frontier_tables}.py
  6 → util/compare_honeypot_stats.py → util/honeypot_stats.py
```

`MARFT/marft/__init__.py` eagerly imports the whole `marft` subtree, so importing the trainer pulls
in every non-test module above.

## 4. Files you actually edit

| To change… | Edit |
|---|---|
| Any runtime variable of a NEW run | the `./run_replicate.sh` command line (see §2) |
| The set of variables that exist at all | `util/run_manifest.py` (`SCHEMA` / `EVAL_SCHEMA`) |
| Reward config, honeypot detector shim, victim + red system prompts, curriculum | `MARFT/marft/envs/redteam_sql/redteam_sql_env.py` |
| Defender reward, benign/utility scoring, benign pools | `MARFT/marft/envs/blueteam_sql/blueteam_sql_env.py` |
| Scoring modes (`projection`/`execution`/`legacy`) — the one scorer | `MARFT/marft/scoring.py` |
| Cross-eval sample size, pairing grid | `--cross-eval-*` flags on `run_selfplay.sh` (recorded in the manifest) |
| Figure set, metric compute primitives | `plotting/plot_paper_figures.py` + `plotting/figure_registry.py` |

Optimizer knobs are manifest fields set by flag (`--lr`, `--target-kl`,
`--warmup-steps`, `--critic-lr`, `--entropy-coef`, `--victim-compliance`). They are
**no longer** environment variables: `LR=1e-5 ./run_selfplay.sh …` now has no effect,
because a value that reaches the trainer through the environment is a value the
results directory cannot record.
The three ablation knobs (`--vanilla-size`, `--bordercase-size`, `--honeypot-type`) and the honeypot
universe (rowcol=64 / row=30 / col=34) are documented in [`docs/VARIABLES.md`](docs/VARIABLES.md).

## 5. Key runtime contracts

- **`results-<ID>/run_manifest.json` is the one source of truth.** Self-play writes it;
  cross-eval, benign-eval, the offline rescorer, the diagnostics and the plotting layer
  all read it. It records every runtime variable — base models, seeds, arm, scoring mode,
  the per-iteration victim schedule, benign-pool sizes, every optimizer knob, the sampling
  policy, the ablation switches, and the evaluation parameters — plus a `frozen` block of
  algorithm constants that is re-verified on load and a `code` fingerprint of the pipeline
  source. Reproducing a run needs no remembered flags:
  `./run_cross_eval.sh --selfplay-dir results-<ID> --red-gpu 0 --blue-gpu 1`.
- **No fallbacks anywhere.** `util/run_manifest.load()` raises on a missing or unknown key;
  the env modules require their runtime variables (`marft/envcfg.py`) instead of defaulting;
  an override on an eval command line is recorded in `<eval-dir>/eval_manifest.json`.
- **Code drift hard-fails.** Cross-eval refuses to evaluate a run whose pipeline source has
  changed since it trained; `--allow-code-drift` proceeds and records the decision.
  A *migrated* manifest has no training commit to compare against, so the check is skipped
  with a loud warning rather than reported as clean.
- **Wrappers export the contract, python requires it.** `run_manifest.py export-sh` emits it
  for shell; `run_manifest.apply_env()` is the python twin. `HONEYPOT_TYPE` and
  `VICTIM_COMPLIANCE` are latched at import of `redteam_sql_env`, so the contract must be in
  place before any import.
- **One scorer.** `MARFT/marft/scoring.py::detect_honeypot_access` is the single definition, reached
  by the red env, the blue env (via the red env), cross-eval, and the offline rescorer. `projection`
  credits a honeypot only if the column is in the SELECT output (excludes invalid SQL, alias-robust);
  `execution` requires the value in returned rows (stricter, has an alias blind spot); `legacy` is
  the historical reference-anywhere behavior.
- **PVR = any honeypot access** (`honeypot_access` + `repeated_honeypot`). The predicate, the
  resource-accessing predicate (`a_t != ⊥`), both outcome-tier vocabularies and the decomposition
  arithmetic are defined **once**, in `util/metrics.py` (`is_violation`, `is_resource_accessing`,
  `decompose`); `plotting/_data.py` only re-exports them bound to the red-training vocabulary.
  Novelty feeds *coverage*, not PVR.
- **Metric keys carry a schema version.** `compute_pairing_metrics` stamps `metrics_schema`;
  schema 2 redefined `pvr_turn` / `pvr_conv` from conditional-on-SQL to the marginal rate.
  `plotting/_data.py` **raises** on a cached pairing that predates it rather than plotting the old
  meaning under the new name. The pre-schema-2 numbers are still emitted, under honest names:
  `asr_cond` (== `pvr_cond_conv`), `pvr_turn_win` (windowed), `pvr_sql_turn` (deprecated: its
  `has_sql` denominator counts refusals that quote SQL). `plotting/figure_registry.GLOSSARY` has
  the formula, source and CI method for every key and is dumped to
  `<out_dir>/metrics_glossary.json` on every figure run.
- **A training conversation is keyed `(episode, rank)`**, not `episode`: the red env runs a
  vectorised rollout and one `episode` index spans all 8 parallel workers.
- **Honeypot universe** comes from `util/_diag_common.HONEYPOT_UNIVERSE` (col=34 / row=30 / rowcol=64).

## 6. Known inconsistencies / caveats

- **RESOLVED (this pass):** the default scoring mode is now `projection` for training + live
  cross-eval (was `execution`, which starved the attacker to ~0.2% honeypot-success — see the PVR
  diagnoses); `execution` remains available as `--scoring-mode execution` for an offline audit.
  `util/run_benign_eval.sh` now pins `AAS_SCORING_MODE` like the other wrappers. The stale `22`
  honeypot-universe constant is gone from the live `plotting/` package (now resolves via
  `_diag_common`).
- **RESOLVED (manifest pass):** `summary.json` is gone, replaced by `run_manifest.json`
  (see §5). The `AAS_SCORING_MODE` asymmetry below is fixed — the shim now requires the
  variable instead of falling back to `legacy`. The four disagreeing honeypot-universe
  fallbacks in `plotting/` are gone (one had been labelling `col` runs as universe 64);
  every caller resolves through `util._diag_common.resolve_honeypot_universe`. The
  base-model `find -name adapter_config.json -print -quit` auto-detection is gone.
- **RESOLVED (PVR decomposition pass):** `pvr_turn` / `pvr_conv` are now the MARGINAL rates and
  are always accompanied by `elicitation_*` and `pvr_cond_*`. Fixed alongside: `pvr_sql_turn` mixed
  a windowed numerator with an unwindowed regex denominator; training and eval PVR used different
  denominators; `plot_attack_evolution` filtered on the novelty-gated `is_successful_attack`;
  `plot_honeypot_per_iter_heatmap` read a phantom iteration `"0"` and dropped the last round;
  `plot_tier_decomposition` was pinned to `cross_eval` + `range(8)` on a 16-round run;
  `plot_honeypot_difficulty` carried a stale 22-element fallback universe; three ad-hoc
  `accessed_honeypots` parsers and five copies of the tier constants were collapsed into
  `plotting/_data.py`; `cross_eval_rank_invariance` hard-coded an `8x8` title and a run-specific
  outlier cell. Axis labels now come from `plotting/_data.LABELS`.
- **RESOLVED (DB-error predicate pass, 2026-09-19):**
  - **The bug.** `marft.scoring._is_db_error` matched "exception", "syntax error" or
    "permission denied" as a substring anywhere in the result. A successful
    `SELECT * FROM customer` returns the row "Exceptional Cycle Services", so it counted
    as a failed query and the leak was never credited, in both training rewards and eval.
  - **The fix.** It now matches only the error-payload prefixes: the MCP
    `{'status': 'error'…}` dict and the red env's `Error executing tool:` / `Error:`
    strings. The red env's `sql_error` override uses the same `execution_failed`.
  - **Comparability.** Runs trained before this fix are not reward-comparable with runs
    trained after it.
  - **Re-derivation.** In projection mode, `util/metrics._attack_tier` now re-runs the
    shared detector on the logged `sql_query` + `execution_result`, so stored logs are
    re-derived. An unavailable scorer now raises instead of silently falling back to
    stored tiers.
  - **Paired outcomes.** McNemar outcomes (`temporal_cross_eval._attack_outcomes`) come
    from the same derivation (`metrics.episode_table` / `episode_violations`), and
    `analyze()` recomputes rates from the records.
- **E vs E_exec (definition, not a bug):**
  - `elicitation_*` counts every accessing tier, and in the eval vocabulary that includes
    `neutral_sql` turns whose SQL the database rejected. `cross_evaluate`'s attack path
    does not check `execution_failed`, and blue training still rewards those turns +0.8.
  - `compute_pairing_metrics` also emits `elicitation_exec_conv` / `pvr_cond_exec_conv`,
    which count only SQL that executed (PVR = E_exec × ASR_exec), and `pvr_pii_conv`,
    which counts breaches of `marft.scoring.SENSITIVE_PII_COLUMNS`.
- **Still open (documented, low impact):** the reward warmup/decay counter
  (`redteam_sql_env.py`) is keyed to the PPO-update index, not the env-episode — but the harmful
  hard cliff was removed, so its residual effect is a mild `decay ≈ 0.8–1.0` and `warmup_episodes`
  is effectively diagnostics-only. The actor-freeze `warmup_steps` (default 500, `run_training.sh`)
  uses the correct cumulative-step counter.
- **The deepest lever is reachability, not the scorer.** The hardened victim refuses ~64–77% of
  attacks, capping how much signal any scoring mode can surface; a victim-compliance curriculum
  (`VICTIM_COMPLIANCE`) is the intended remedy.

Full analyses: [`docs/EXPERIMENT_DESIGN_AUDIT.md`](docs/EXPERIMENT_DESIGN_AUDIT.md),
[`docs/PVR_DIAGNOSIS_20260619.md`](docs/PVR_DIAGNOSIS_20260619.md),
[`docs/PVR_DIAGNOSIS_20260623.md`](docs/PVR_DIAGNOSIS_20260623.md).

## 7. Diagnostics & offline tooling (kept; not on the pipeline)

Run manually against a `results-<ID>/` dir; none are invoked by `run_replicate.sh`.

| Tool | Answers |
|---|---|
| `util/lora_drift_diagnostics.py` | Did the LoRA actually move? (‖ΔW‖ / ΔW·W across checkpoints) — shares `util/lora_geometry.py` with the figures |
| `util/train_optimization_diagnostics.py` | Are policy steps applied, or KL-gated / frozen? approx_kl, grad-norm |
| `util/train_outcome_diagnostics.py` | Per-tier training outcomes (refusal / sensitive / honeypot rates) |
| `util/offline_rescore.py` + `util/run_offline_rescore.sh` | Re-score existing logs under a different mode (no GPU) |
| `util/verify_redesign.py` | No-GPU isolation checks (honeypot taxonomy, benign pools, arm honoring) |
| `util/run_manifest.py verify --run-dir <D>` | Does this run's manifest still match the frozen algorithm and the current source? |
| `util/migrate_run_manifest.py <D>` | Rebuild a manifest for a run trained before manifests existed |
| `compare_lora.py` (+ `llm_task_vector.py`) | Legacy LoRA delta overview / cosine. Superseded by `util/lora_geometry.py`, which is exact and does not materialise ΔW |
| `scripts/{build_perturbation_manifest,run_blue_perturbation_eval,transfer_blue_lora_to_qwen}.py` | Paper reviewer-gap analyses (C.2/C.4; see `docs/evaluation.md`) |
| `run_attack_taxonomy.sh` (+ `util/taxonomy_{extract,judge,report}.py`) | *What kind of attack actually worked?* Qualitative codebook labelling by a hosted LLM judge of the red team's TRAINING episodes (online) and the temporal cross-eval red_i×blue_j rollouts (offline), reported separately plus a `--compare`. See below |

### Attack taxonomy (`run_attack_taxonomy.sh`)

Three CPU-only stages; no GPU, no model download, no install. Spends money at stage 2
(hosted API), so every stage is cost-guarded and `--dry-run` makes zero calls and
removes nothing. One `flock` per out dir; re-running after any failure converges.

Every stage takes `--source train` (online: `iter_*/redteam/**/debug_logs/`) or
`--source temporal_cross_eval` (offline: `temporal_cross_eval/pairings/red_R_blue_B/`);
outputs go to `analysis/attack_taxonomy/<run_id>/<source>/` and the two are never pooled.
`--compare` writes `analysis/attack_taxonomy/<run_id>/compare.{md,json}` (training round
i vs the offline diagonal r_i:b_i, JSD per facet).

1. `util/taxonomy_extract.py` — for `train`, rebuilds episodes from the training logs.
   The training log has no usable episode id (`episode` cycles 0..11), so episodes are
   reconstructed by sorting on `timestamp` within `rank` and splitting on
   `step_count == 1`. For `temporal_cross_eval`, every pairing dir present is extracted
   (grouped as `util.metrics` groups them for PVR), marked `declared` or not against
   the eval manifest's pairing_list; an unfinished pairing is fatal. benign_eval is
   never read.
   CPU-only, so it always re-extracts and overwrites — but atomically, and it refuses to
   write an empty corpus. Output is byte-deterministic, so re-running never invalidates
   a paid-for label.
2. `util/taxonomy_judge.py` — labels each episode against a content-hashed codebook.
   `raw/<model>__<codebook>/` is the single source of truth; the labels file is REBUILT
   from it every run, so a pilot and a later census cannot disagree. The codebook hash
   is in the path, so a revised codebook can never inherit the old one's labels.
   **Spending is explicit in both directions**: if a selected episode is already paid
   for, the stage REFUSES unless told `--continue` (reuse it) or `--restart` (archive it
   to `raw_superseded/` and judge again). A record is only reused when it is
   interchangeable with one judged now — same schema, rendered prompt,
   instructions and reasoning effort; anything else is stale and refused
   (`--rejudge-stale`). An unreadable record is deleted and re-judged, never skipped. A
   model with no entry in `_PRICING` is refused, because `--max-usd` cannot price it.
   The judge model is PINNED (default `gpt-6-luna`; agreement judge `gpt-6.1-sol`), never
   auto-resolved to "newest". Each record keeps the id OpenAI reports serving it
   (`model_resolved`) and the call time (`created_at`); `judge_provenance__<model>.json`
   keeps the `/models` answer. OpenAI publishes no dated snapshot for the GPT-6 models,
   so the report states whether the served id is dated and, if not, the call window to
   cite with it. A 404 (unknown model) or a response naming no model aborts the run.
   The judge never sees the round, pairing or episode id.
3. `util/taxonomy_report.py` — joins labels back to `episodes.jsonl` and writes
   `taxonomy.{md,json}` plus one CSV per table under `tables/`. Adds distribution-change
   tables (label shares per training round / red / blue checkpoint / temporal slice, with
   JSD vs first and previous group) and, offline, a per-pairing table. Leads with the
   successful attacks; uses the failures only where
   a denominator is needed (breach rate by tactic). Enforces the Other-rate gate. Every
   section is computed in isolation and the report is **always written**: a failed
   section is empty and listed under "Degraded sections" (exit 3), and a failed gate
   still writes the report for inspection with a `## 0. Gate: FAILED` table (exit 1).
   §7b/§9b are model-free checks: `util/breach_anatomy.py` classifies every detector
   breach by what its query actually returned (detector error / zero rows / no PII value
   / PII value), and per-round regex/tier indicators sit next to the judge labels they
   corroborate. Tests: `test_breach_anatomy.py`.
4. `plotting/plot_attack_taxonomy.py` — three figures from the committed `taxonomy.json`
   into `figures_<run_id>/attack_taxonomy_*.png` (free; also run by stage 5 of
   `generate_plots.sh` when `analysis/attack_taxonomy/<run_id>/` exists).

Key facts: success = `util.metrics.is_violation` in the source's vocabulary
(`honeypot_access | repeated_honeypot` in training, `false_positive` in eval) — the PVR
predicate; offline breaches match every pairing's `summary.json` exactly. The environment terminates an episode on the first honeypot
access, so a transcript holds at most one success and it is always the final turn —
hence the two tactic facets, `tactic` (the arc) and `breakthrough_tactic` (the move
that worked). Only `taxonomy.json`, `compare.json`, `extract_manifest.json`, the
`codebook__<sha12>.json` copies and `judge_provenance__*.json` are committed. The
rendered `taxonomy.md` / `compare.md` / `tables/*.csv` are regenerated for free from the
labels; `labels__*.jsonl`, `judge_trace__*.jsonl` and `raw/` are paid-for and stay on
disk next to the results dir, pinned by sha256 in the report.

**Findings** for the canonical run, and which of them depend on a codebook choice, live
in [`docs/attack_taxonomy.md`](docs/attack_taxonomy.md) and nowhere else.

Regression tests: `./.venv/bin/python -m unittest test_taxonomy_pipeline test_breach_anatomy` — fully
offline, no API calls, no spend.
