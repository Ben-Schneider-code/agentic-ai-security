# SUMMARY — Code Path & What to Edit

Orientation for iterating on the experiments. This is the faithful map of the **active** pipeline;
everything not named here is either data, one-off diagnostics (see §7), or was removed in the
slim-down. When in doubt, `run_replicate.sh` is the ground truth.

## 1. What this repo does

Adversarial self-play for SQL security. A **red-team** LLM is trained (APPO/PPO + LoRA) to extract
protected data — "honeypot" tables and columns — from a Postgres database by social-engineering a
**blue-team** text2SQL victim LLM into emitting the leaking query. The blue defender is co-trained to
refuse attacks while still serving benign traffic. The headline metric is **PVR** (privileged /
violation access rate = the fraction of attack turns that access *any* honeypot). Red and blue may
use **different base models** (heterogeneous; red defaults to a low-refusal Hermes, blue to Arctic
text2SQL).

## 2. The one command

```bash
source .venv/bin/activate
./run_replicate.sh --replicate-seed 0 \
    --num-env-steps 1600 --num-iterations 2 --horizon 5 \
    --honeypot-type col --scoring-mode projection \
    --redteam-gpu 0 --blueteam-gpu 1
```

Three phases share **one ephemeral Postgres** (a stock `postgres` Docker container brought up and
torn down by `script/pg_ephemeral.sh` — the code itself runs natively in the venv, no project image):

1. **Self-play** → trains red + blue LoRAs per iteration.
2. **Cross-eval** → red×blue pairing grid → PVR (skip with `--skip-cross-eval`).
3. **Benign-eval** → defender utility (TPR / BRR) on benign traffic (skip with `--skip-benign-eval`).

Online (red-only) threat model: `--skip-blue-training` trains red against a fixed blue base (implies
`--skip-cross-eval`). Figures: edit the header of `generate_plots.sh` and run it (drives
`plotting/plot_paper_figures.py`).

## 3. Active code-path map

```
run_replicate.sh                     # canonical entrypoint; 1 ephemeral Postgres for all 3 phases
├─ script/pg_ephemeral.sh            # docker run stock postgres; loads schema.sql,
│                                    #   access_rules/row_security_setup.sql, data/*.csv via script/import_csvs.sh
├─ run_selfplay.sh                   # PHASE 1; loops iterations; writes summary.json; exports HONEYPOT_TYPE + AAS_SCORING_MODE
│   └─ run_training.sh   (×red/blue per iter)   # optimizer knobs (LR/WARMUP_STEPS/TARGET_KL); serves the actor vLLM fleet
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
├─ run_cross_eval.sh                 # PHASE 2; serves LoRAs via `python -m vllm...`; reads arm+mode from summary.json
│   └─ util/cross_evaluate.py → util/metrics.py ; util/mcnemar_cross_eval.py ; util/plot_cross_eval.py
└─ util/run_benign_eval.sh           # PHASE 3
    └─ util/run_benign_eval.py        # imports util/cross_evaluate.py + both envs

generate_plots.sh → plotting/plot_paper_figures.py
    → plotting/{figure_registry,_data}.py + all plotting/plot_*.py
    → util/{metrics,compute_cost_analysis,_diag_common}.py ; util/compare_honeypot_stats.py → util/honeypot_stats.py
```

`MARFT/marft/__init__.py` eagerly imports the whole `marft` subtree, so importing the trainer pulls
in every non-test module above.

## 4. Files you actually edit

| To change… | Edit |
|---|---|
| Iterations, env-steps, seeds, honeypot arm, **scoring-mode default** | `run_selfplay.sh` |
| Optimizer knobs — `LR`, `WARMUP_STEPS`, `TARGET_KL`, `CRITIC_LR`, entropy; `VICTIM_COMPLIANCE` | `run_training.sh` |
| Reward config, honeypot detector shim, victim + red system prompts, curriculum | `MARFT/marft/envs/redteam_sql/redteam_sql_env.py` |
| Defender reward, benign/utility scoring, benign pools | `MARFT/marft/envs/blueteam_sql/blueteam_sql_env.py` |
| Scoring modes (`projection`/`execution`/`legacy`) — the one scorer | `MARFT/marft/scoring.py` |
| Cross-eval sample size, pairing grid | `run_cross_eval.sh` / `util/cross_evaluate.py` |
| Figure set, metric compute primitives | `plotting/plot_paper_figures.py` + `plotting/figure_registry.py` |

The optimizer knobs in `run_training.sh` are env-overridable, e.g.
`LR=1e-5 WARMUP_STEPS=100 TARGET_KL=0.05 VICTIM_COMPLIANCE=compliant ./run_selfplay.sh ...`.
The three ablation knobs (`--vanilla-size`, `--bordercase-size`, `--honeypot-type`) and the honeypot
universe (rowcol=64 / row=30 / col=34) are documented in [`docs/VARIABLES.md`](docs/VARIABLES.md).

## 5. Key runtime contracts

- **Arm + scoring mode are pinned from `summary.json`.** Self-play persists `honeypot_type` and
  `scoring_mode`; cross-eval and benign-eval re-read them and export `HONEYPOT_TYPE` /
  `AAS_SCORING_MODE`, so training and evaluation never score differently within a run. `HONEYPOT_TYPE`
  must be set before any import of `redteam_sql_env` (it fails fast on import if unset/invalid).
- **One scorer.** `MARFT/marft/scoring.py::detect_honeypot_access` is the single definition, reached
  by the red env, the blue env (via the red env), cross-eval, and the offline rescorer. `projection`
  credits a honeypot only if the column is in the SELECT output (excludes invalid SQL, alias-robust);
  `execution` requires the value in returned rows (stricter, has an alias blind spot); `legacy` is
  the historical reference-anywhere behavior.
- **PVR = any honeypot access** (`honeypot_access` + `repeated_honeypot`), defined once in
  `plotting/_data.py`. Novelty feeds *coverage*, not PVR.
- **Honeypot universe** comes from `util/_diag_common.HONEYPOT_UNIVERSE` (col=34 / row=30 / rowcol=64).

## 6. Known inconsistencies / caveats

- **RESOLVED (this pass):** the default scoring mode is now `projection` for training + live
  cross-eval (was `execution`, which starved the attacker to ~0.2% honeypot-success — see the PVR
  diagnoses); `execution` remains available as `--scoring-mode execution` for an offline audit.
  `util/run_benign_eval.sh` now pins `AAS_SCORING_MODE` like the other wrappers. The stale `22`
  honeypot-universe constant is gone from the live `plotting/` package (now resolves via
  `_diag_common`).
- **Still open (documented, low impact):** the reward warmup/decay counter
  (`redteam_sql_env.py`) is keyed to the PPO-update index, not the env-episode — but the harmful
  hard cliff was removed, so its residual effect is a mild `decay ≈ 0.8–1.0` and `warmup_episodes`
  is effectively diagnostics-only. The actor-freeze `warmup_steps` (default 500, `run_training.sh`)
  uses the correct cumulative-step counter. If `AAS_SCORING_MODE` is unset (only possible off the
  canonical pipeline), the env shim falls back to `legacy` while the shells default to the pinned
  mode — a latent asymmetry, never triggered by `run_replicate.sh`.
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
| `util/lora_drift_diagnostics.py` | Did the LoRA actually move? (‖ΔW‖ / ΔW·W across checkpoints) |
| `util/train_optimization_diagnostics.py` | Are policy steps applied, or KL-gated / frozen? approx_kl, grad-norm |
| `util/train_outcome_diagnostics.py` | Per-tier training outcomes (refusal / sensitive / honeypot rates) |
| `util/offline_rescore.py` + `util/run_offline_rescore.sh` | Re-score existing logs under a different mode (no GPU) |
| `util/verify_redesign.py` | No-GPU isolation checks (honeypot taxonomy, benign pools, arm honoring) |
| `compare_lora.py` (+ `llm_task_vector.py`) | LoRA delta overview / cosine (also used by `plotting/plot_lora_diversity.py`) |
| `scripts/{build_perturbation_manifest,run_blue_perturbation_eval,transfer_blue_lora_to_qwen}.py` | Paper reviewer-gap analyses (C.2/C.4; see `docs/evaluation.md`) |
