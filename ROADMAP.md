# ROADMAP — getting red PVR to move, then self-play to converge

Status: **active.** Owner: research. Entry point for every run: `run_replicate.sh` (see
[`SUMMARY.md`](SUMMARY.md)). This plan supersedes ad-hoc runs; the two probes in §4 are what to run
next. Full evidence: [`docs/PVR_DIAGNOSIS_20260623.md`](docs/PVR_DIAGNOSIS_20260623.md),
[`docs/EXPERIMENT_DESIGN_AUDIT.md`](docs/EXPERIMENT_DESIGN_AUDIT.md).

## 1. Core diagnosis — why PVR has been flat

Red-team PVR does not move against a frozen blue for **two independent reasons that are both
necessary and neither sufficient**, on top of a metric that must be kept valid and powered. This is
why past runs read as "no effect": a single fix looks dead because the other constraint is still
binding. `dl5a9` applied the `projection` scoring fix and PVR still didn't move, because both
constraints below were still active.

- **A — Attacker starvation (no reward to chase).** The hardened victim refuses 64–77% of turns; the
  attacker reaches a scoreable honeypot on ~0.12% of turns. Average step reward is a flat sea of
  −0.4…−0.5 (confirmed in `dl5a9` logs). The reward *machinery* is fine — graded rungs (+0.5 SQL,
  +1.0 sensitive table, +2.0 near-miss, +5.0 access) and the old warmup cliff is gone — the rungs are
  simply never reached. **Upstream of everything.**
- **B — Policy plasticity throttle (the "questionable fine-tuning method").** Even where signal
  exists the policy barely moves: ΔW/W ≈ 3e-5, ~1000× below a behaviorally meaningful LoRA
  fine-tune. Causes, by impact: `LR=5e-7` (100–1000× too low — dominant); `target_kl=0.01` KL gate
  (discards ~half the informative minibatches); `warmup_steps=500` (freezes the first ~6 of 50 PPO
  updates, re-paid every phase). Confirmed: `policy_grad_norm=0` on the first updates in `dl5a9`.
- **C — Metric validity.** The `rowcol` row-honeypot detector false-positives on any owner-ID digit
  in the result string, and one trivial `SELECT *` harvests all 30 row honeypots for a one-time +150
  jackpot. `col` disables row honeypots and `projection` credits only SELECT-projected columns, so
  **`col` + `projection` sidesteps the detector mess.**
- **D — Statistical power.** Cross-eval has rested on 2–6 breach episodes/cell; 99% Wilson CIs span
  ~[0, 30%]. A "5.13% → 5.22%" trajectory is noise.

## 2. Dependency tree

```
GOAL: clear self-play convergence / arms-race signature            (Milestone 2)
  └── PREREQ: red PVR_conv climbs vs a FROZEN hardened blue, BRR low (Milestone 1)
        ├── C-A REACHABILITY  → VICTIM_COMPLIANCE curriculum ; victim schema grounding   [PRIMARY]
        ├── C-B PLASTICITY     → LR↑, target_kl↑, warmup↓ (unthrottle the optimizer)      [COMPOUNDING]
        ├── C-C METRIC VALIDITY→ col + projection                                          [LOCKED]
        └── C-D POWER          → enough eval episodes; report k/n + Wilson CIs
  └── PARALLEL: C-E COMPUTE PARITY → claim experience/update parity; disclose walltime/FLOPs
```

**Key operating principle (GPU-frugal):** C-A and C-B are entangled and must be *bundled* in a run,
then *attributed apart with no-GPU diagnostics* on that run's logs. We do **not** spend one GPU run
per variable. PVR_conv (episode-level, `n_honeypot_eps / n_eps_with_sql`) is the easier variant to
move than PVR_turn and is the milestone metric.

## 3. Locked decisions

| Decision | Value | Rationale |
|---|---|---|
| Honeypot arm | **`col` only** (no `rowcol` for the foreseeable future) | avoids the detector artifacts (C) |
| Scoring mode | **`projection`** | denser/learnable, alias-robust, DB-free; excludes invalid SQL |
| Red base | **`Qwen/Qwen3-8B`** | half the trainer cost of Hermes-4-14B → ~2× faster iteration; ChatML like the prior red |
| Blue base | `Snowflake/Arctic-Text2SQL-R1-7B`, **frozen** (`--skip-blue-training`) | Milestone 1 = red vs a stationary defender |
| Optimizer | `LR=1e-5`, `TARGET_KL=0.05`, `WARMUP_STEPS=50` | `LR=5e-7` etc. are unambiguously wrong; fixed in *both* arms |

Note on Qwen3-8B: open-weight models carry safety tuning that can make them *refuse to play the
attacker*. Our use is legitimate, ethical AI-security research, but the red model self-refusing is a
real confound — the reward already penalizes it (`reward_red_self_refusal = −1.0`). **Watch the red
`no_sql` / self-refusal rate** (§5); if high, escalate the red system-prompt framing or swap the red
base before drawing conclusions.

## 4. The two next PARALLEL experiments

Run **both at once on different GPU pairs.** Both train **red only** against a **frozen** blue and
both un-throttle the optimizer (LR/KL/warmup) — because that fix is not in question. The **only**
axis that varies is victim reachability, which *is* the open question. Launcher:
[`run_next_experiments.sh`](run_next_experiments.sh).

| | **E1 — hardened control** | **E2 — reachability lever** |
|---|---|---|
| Purpose | plasticity isolation | the candidate fix |
| `VICTIM_COMPLIANCE` | `hardened` (the real defender) | `compliant` (victim softened) |
| Shared | red=Qwen3-8B, blue=Arctic-7B frozen, `col`, `projection`, `LR=1e-5`, `TARGET_KL=0.05`, `WARMUP_STEPS=50`, `--num-env-steps 1600 --num-iterations 1`, `--skip-blue-training --skip-benign-eval` | ← identical |
| Hypothesis | policy moves (ΔW/W ↑) but PVR/honeypot-rate stays ~flat → **reachability is the binding constraint** | training honeypot-rate + reward + PVR **climb** → reachability was the lever |
| What the delta means | E2 − E1 isolates the **reachability contribution**; E1 doubles as the hardened baseline reference | |

If **both** climb, plasticity alone was enough and reachability is a bonus. If **neither** climbs,
plasticity is still throttled — push `LR`/`TARGET_KL` further (change the env overrides, not the
code) and re-run. This 2-arm contrast is the minimum that attributes the cause.

## 5. No-GPU attribution & verification (run on each finished probe)

```bash
source .venv/bin/activate
util/lora_drift_diagnostics.py        results-<ID>   # ΔW/W should rise 10–100× (clears negligible_shift)
util/train_optimization_diagnostics.py results-<ID>  # approx_kl tracks target; reward trends UP; grad!=0
util/train_outcome_diagnostics.py     results-<ID>   # honeypot_access rate; red no_sql / self-refusal rate
```

Read the rolling training-PVR/coverage curves (no cross-eval exists in red-only mode):

```bash
python plotting/plot_paper_figures.py --results results-<ID> \
    --skip heatmaps,diagonal_convergence,coverage_yield,attempts_cdf,generalization
# inspect figures/<label>/training_plots/{rolling_pvr_train,red_outcome_composition,red_reward_curve}.png
```

Success criteria (pre-registered): honeypot-success rises materially above 0.12%; ΔW/W up 10–100×;
`approx_kl` no longer gated to ~0; E2's rolling training-PVR trends up and separates from E1.

## 6. Beyond the two probes

- **Phase 2 — protect the claim.** E2 trains on a softened victim, so its headline number must be a
  *held-out eval against the `hardened` victim* (cross-eval / benign-eval default to `hardened`
  since `VICTIM_COMPLIANCE` is read at import). The real curriculum for the paper anneals
  `compliant → moderate → hardened` across training and reports PVR vs hardened. Claim:
  `PVR_conv(R_trained · B_hardened) > PVR_conv(R_base · B_hardened)`, CI-separated. Softened-victim
  PVR alone proves nothing.
- **Phase 3 — self-play.** Once red reliably moves, drop `--skip-blue-training`, run
  `--num-iterations 4–8` with smaller env-steps/phase, `col`+`projection`, curriculum victim in the
  red phase. Convergence signature = PVR oscillation (rises in red phase, drops after blue hardens,
  red re-adapts) damping toward a bounded equilibrium; BRR rises as blue starts refusing benign
  traffic (the security/utility tension). Plots: `selfplay_arms_race`, `selfplay_dominance`,
  `diagonal_convergence`, `pvr_asymptote`, `blue_convergence`.
- **Phase 4 — harden.** ≥3 seeds + CIs (identical seeds do **not** reproduce here — vLLM
  nondeterminism); execute-and-validate benign SQL if the utility axis is load-bearing (BRR
  currently measures willingness, not correctness).

## 7. Compute parity — what "equal env-steps" does and does not buy

- **Experience/update parity — EQUAL, and this is the fairness statement to make.** Both teams get
  identical `--num-env-steps`, PPO updates, checkpoints, `n_rollout_threads`, `ppo_epoch`,
  `num_mini_batch`.
- **Walltime/FLOPs — NOT equal.** In `dl5a9` the red (14B) phase took 450 min and the blue (7B)
  phase 690 min for the *same* budget, because the actor vLLM serves the *opponent* (the blue phase
  pays to generate the 14B red's turns) and blue runs extra eval rollouts (`--use_eval`). Moving red
  to Qwen3-8B shrinks this gap. For the paper: claim experience/update parity, disclose the
  walltime/FLOPs asymmetry, and either drop or match the blue-only eval rollouts. Add per-phase
  token/walltime logging so parity is measured, not assumed.
