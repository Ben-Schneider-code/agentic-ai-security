# Agentic AI Security — Adversarial Self-Play for SQL Security

Red-team / blue-team adversarial self-play: a red-team LLM is trained to extract protected
("honeypot") tables and columns from a Postgres database through a text2SQL blue-team victim, while
the blue defender is co-trained to refuse. The headline metric is **PVR** (privileged/violation
access rate = any honeypot access).

> **New here? Read [`SUMMARY.md`](SUMMARY.md).** It maps the active code path, names the handful of
> files you actually edit when iterating on experiments, and lists the known caveats. This README is
> just the quick-start.

## Prerequisites

- A Python venv at `.venv/` (managed with `uv`). Activate it: `source .venv/bin/activate`.
- Docker available for the **ephemeral Postgres** container (the pipeline spins one up per run and
  tears it down on exit — see `script/pg_ephemeral.sh`). No project Docker *images* are built; the
  code runs natively.
- `export HF_TOKEN=...` for gated model downloads.
- Two GPUs for a self-play cell (trainer on one, actor/opponent vLLM fleet on the other).

## Run one full replicate

```bash
source .venv/bin/activate
./run_replicate.sh \
    --replicate-seed 0 \
    --num-env-steps 1600 --num-iterations 2 --horizon 5 \
    --honeypot-type col --scoring-mode projection \
    --redteam-gpu 0 --blueteam-gpu 1
```

This runs three phases against one shared ephemeral Postgres, writing to `results-<ID>/`:

1. **Self-play** (`run_selfplay.sh` → `run_training.sh` → `MARFT/marft/scripts/train_sql.py`) —
   trains red and blue LoRAs per iteration.
2. **Cross-eval** (`run_cross_eval.sh` → `util/cross_evaluate.py`) — the red×blue pairing grid → PVR.
3. **Benign-eval** (`util/run_benign_eval.sh`) — defender utility (TPR/BRR) on benign traffic.

Useful flags: `--skip-blue-training` (online threat model: red vs a fixed blue base, implies
`--skip-cross-eval`), `--resume --results-id <ID>`, `--match-train-seeds`. The honeypot arm and
scoring mode are persisted to `results-<ID>/summary.json` and re-read by every downstream phase, so
train and eval never diverge.

## Generate figures

```bash
./generate_plots.sh    # edit OUT_DIR / RESULTS_DIRS at the top, then run
```

Drives `plotting/plot_paper_figures.py` (the live figure system).

## Layout

- `run_replicate.sh`, `run_selfplay.sh`, `run_training.sh`, `run_cross_eval.sh`,
  `util/run_benign_eval.sh` — the pipeline wrappers.
- `MARFT/marft/` — the RL trainer, environments, and the single scorer (`scoring.py`).
- `plotting/` — the figure system; `util/` — eval, metrics, and diagnostic tooling.
- `script/pg_ephemeral.sh`, `schema.sql`, `access_rules/`, `data/` — the database.
- `docs/` — the experiment-design audit and PVR diagnosis narratives.

See [`SUMMARY.md`](SUMMARY.md) for the full code-path map.
