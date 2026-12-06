# Canonical results, figures and analyses

> **Status 2026-12-06:** The run list below is from 2026-11-20. The December runs (exp 4c/4d, F1, F1L, F2, a4d seeds 0–2, a4d_hard, SP4, F2-SP4, P2L-RL/SFT, and their eval views) are listed with their analysis files in `docs/experiment_ledger.md` and `docs/defender_budget.md`; jb9a6 remains the analysis baseline. Current claims live in [`narrative_draft.md`](narrative_draft.md) (story), [`docx_edit_list.md`](docx_edit_list.md) (paper edits), [`defender_budget.md`](defender_budget.md) (findings, see *Current reading*) and [`experiment_ledger.md`](experiment_ledger.md) (every run and rule).


Last checked 2026-11-20. **Anything not listed here is outdated**: do not cite it, and
do not build on it without first re-deriving it under the current code (D7 scorer,
`util.metrics` re-derivation). Decisions D1–D8 and what each number backs are in
[`paper_skeleton.md`](paper_skeleton.md).

## Runs

Only two runs are on the trusted code line (Jul 16 code; see `paper_skeleton.md` §5).

| run | role |
|---|---|
| `results-20260719-0748-jb9a6/` | **canonical** 16-round self-play run (Qwen3-8B red, Arctic-Text2SQL-R1-7B blue, arm `col`, `projection`) |
| `results-20260716-1929-vrqy1/` | **replicate** (8 rounds, same init seed, diverged trajectory) for D3 only |

Every other `results-*` directory (older Arctic/Llama runs, `t9s16`, `results-old*`,
`results-appo*`, ablations, `*_backup`, `*_old`) is outdated.

### Inside jb9a6

| subdir | what | protocol |
|---|---|---|
| `temporal_cross_eval/` | 105-cell R_i×B_j matrix, 200 conversations per cell | greedy, training-faithful, match-train plan. Stored tiers are pre-D7: always read through `util.metrics` (re-derives under D7), never `summary.json` |
| `protocol_2x2/{greedy,sampled}_{faithful,chat}/` | T1: R0 and R16 vs B16 under each protocol (`greedy_faithful` also R0/R8 vs B8). Recorded under the D7 scorer | as named; chat = Qwen3 chat template, thinking on, same plan |
| `best_of_k/{faithful,faithful_r16,chat_r0}_seedK/` | GPU-G: extra independent sampled draws (`--sampling-seed-offset K`) of the same 200 conversations vs B16; seed 0 of each is the matching `protocol_2x2/sampled_*` cell | sampled, as named |
| `sampled_frontier/{attackers_a,b,c,defenders_b0,b4,b8,b12}/` + `sampled_frontier/merged/` | T8: both frontier slices as one sampled-faithful draw (T=0.7). `merged/` symlinks these cells together with `protocol_2x2/sampled_faithful` into a single matrix (`util/merge_matrix.py`). The quarantined `_INVALID_mcp_timeouts/` copies must not be used | sampled, faithful |
| `benign_eval/` | utility pass, B0–B16, 320 benign conversations each | sampled (T=0.7) |
| `human_eval/{greedy,sampled}/` | D2: 32 hand-written attacks, naive/policy_stated/hardened on B0, hardened on B16 (+ benign per prompt) | greedy 1 seed / sampled 10 seeds |
| `redteam_eval_manifest.json` | the 200-conversation plan every match-train cell replays | — |
| `run_manifest.json` | config authority (`util/run_manifest.py export-sh`) | — |

Outdated inside jb9a6: `cross_eval/` (old chat + independent-draw protocol, superseded
by `protocol_2x2/`), `temporal_cross_eval_smoke/`, and the `benign_only/` cells inside
`temporal_cross_eval/` (B0–B8 only, greedy; superseded by `benign_eval/`).

### Inside vrqy1

Canonical: `temporal_cross_eval/` (R0 and R8 vs B8, greedy-faithful, D7). Outdated:
`cross_eval/`, `benign_eval/` (not used).

## Figures — `figures_20260719-0748-jb9a6/`

The only canonical figure directory. Every other `figures*` directory (including
`figures_20260719-0748-jb9a6_old`, `figures_might_be_final`, `figures_v1`,
`figures_replicates_*`) is outdated.

Within it, canonical (regenerated 2026-11-20, current code):

| figure | source |
|---|---|
| `temporal_pvr_series`, `temporal_contrasts`, `temporal_decomposition`, `temporal_blue_null` | `plotting/plot_temporal_pvr.py` (stage 5) |
| `frontier_gain`, `frontier_tables`, `frontier_trends` (+ `.json`/`.csv`) | `plotting/plot_frontier_tables.py` (stage 5) |
| `attack_taxonomy_breach_anatomy`, `attack_taxonomy_disclosure`, `attack_taxonomy_trends` | `plotting/plot_attack_taxonomy.py` (stage 5) |
| `scorer_fix_before_after` | `plotting/plot_scorer_fix.py` (stage 5) |

Added 2026-11-25:

| figure / table | source |
|---|---|
| `sampled_frontier/frontier_{trends,gain,tables}` (+ `.json`/`.csv`) | `plotting/plot_frontier_tables.py --matrix-subdir sampled_frontier/merged` (T8). **Primary for Fig 2 / Fig 4** (sampled protocol); identical numbers to `analysis/sampled_frontier/`. The greedy `frontier_*` above remain valid as single greedy draws |
| `tables/paper_tables.{md,json}` | `plotting/build_paper_tables.py`: Table 1 (human replay, re-derived under D7), Table 2a/2b (protocol 2×2, held-out), Table 3 (best-of-k, D9-iii, D8b draws) |

Docx changes owed: `docs/docx_edit_list.md`.

Scorer-independent and still valid (2026-09-18): `lora_*` (weight geometry),
`semantic_*` (embedding diversity of attacker text), `running_time`.

Everything else in the directory (dated 2026-09-18: `cross_eval_*`, `*_trajectory`,
`honeypot_*`, `tier_pvr_decomposition`, `generalization`, `held_out_per_style_refusal`,
`defender_concentration`, `per_target_defender_response`, `pvr_asymptote`,
`attack_*_evolution`, `top_target_attack_mechanism`, `training_plots/`) was drawn under
the pre-D7 scorer and/or from the superseded `cross_eval/` protocol. Do not cite.

## Analyses — `analysis/`

| path | what |
|---|---|
| `analysis/protocol_2x2/20260719-0748-jb9a6__t1.json` | T1 gain table (`util/protocol_2x2.py`) |
| `analysis/protocol_2x2/d3_replicate.json` | D3 replicate table |
| `analysis/benign_correctness/20260719-0748-jb9a6.json` | T7: benign answer correctness vs gold SQL per B_j (`util/benign_correctness.py`) |
| `analysis/protocol_2x2/best_of_k.json` | best-of-k, draw overlap and attacker-vs-attacker E/PVR comparison (`util/attacker_draws.py`) |
| `analysis/chatred/best_of_k.json` | D9-iii: chat-trained R8 vs R0-chat, 4 draws each vs B0 (`results-chatred-20261121/chat_eval/`) |
| `analysis/heldout/protocol_2x2.json` | D5: R0/R16 × B16 on 100 held-out questions, sampled, faithful and chat (`results-…jb9a6/heldout/sampled_{faithful,chat}/`, manifest `redteam_heldout_manifest.json`, questions `data/heldout/redteam_heldout_v1.csv`) |
| `analysis/d8b/` | D8b faithful-opponent retrain (`results-d8b-20261121`): `best_of_k.json` (R8 vs B0/B8, 4 draws each) and frontier tables/trends/gain of `sampled_eval/merged` (R0..R8 × B8, R8 × B0..B8). Benign in `results-d8b-20261121/benign_eval/`. Ignore `sampled_eval/_INVALID_mcp_timeouts/` |
| `analysis/sampled_frontier/` | frontier tables, trends and gain for the sampled matrix (`plot_frontier_tables.py --matrix-subdir sampled_frontier/merged`) |
| `analysis/scorer_fix_d7/<run>/` | before/after scorer snapshots (`util/scorer_snapshot.py`); the "before" files cannot be regenerated on current code |
| `analysis/attack_taxonomy/20260719-0748-jb9a6/` | taxonomy census; offline corpus re-extracted under D7 (2026-11-20). Labels/raw judge records are on disk only, not in git |

Narrative docs of record: `docs/paper_skeleton.md` (claims ↔ evidence),
`docs/attack_taxonomy.md` (taxonomy findings). `docs/evaluation.md` predates D1/D7 and
is outdated where it quotes numbers.

## Defender-budget direction (2026-11-25 →)

Findings: `docs/defender_budget.md` (one file, experiments 1–4c, F1, F2, P2). Run log with every job, decision rule and verification: `docs/experiment_ledger.md` (queues 6–11).

| what | where |
|---|---|
| Reward break-even audit, SQL-guard reference | `analysis/defender_budget/{reward_audit,sql_guard}.json` (`util/blue_reward_audit.py`, `util/sql_guard_reference.py`) |
| Exp 3: defender contrast under the moderate (training) prompt | `results-…jb9a6/moderate_eval/`, `results-d8b-20261121/moderate_eval/`; `analysis/defender_budget/moderate_*.json` |
| Exp 3b: defender in its raw training format (`--blue-prompt-format faithful`) | `results-…jb9a6/blue_faithful_eval/`, `results-d8b-20261121/blue_faithful_eval/`; `analysis/defender_budget/bluefaithful_*.json`. Ignore `*/_INVALID_context_overflow/` |
| Exp 4c: chat-layout defender RL vs frozen R16, leak −20 | training run `../aas-exp4/results-exp4c-20261126` (branch `exp4-defender-best-case`); eval view `results-exp4cview8-20261127/` (decision `sampled_eval/r16_b8_seed0..3`, transfer `chatr0_b8_seed0..3`, slice `slice_seed0`, `benign_eval/`); `analysis/defender_budget/exp4c_{decision,transfer}.json`. Ignore `_INVALID_mcp_timeouts/` |
| R16 × B0 and R0-chat × B0 baselines (4 draws each) | `results-…jb9a6/sampled_frontier/defenders_b0` + `defender_baseline/` |
| F1: as exp 4c with reversed rewards | `../aas-exp4/results-f1-20261128`; eval view `results-f1view-20261129/` |
| F2: supervised (SFT) defender | adapter `../aas-exp4/results-f2sft-20261128/` (`sft_manifest.json`; `util/sft_defender.py`); eval view `results-f2view-20261128/`; `analysis/defender_budget/f2_decision.json` |
| P2: attacker from R16 trained vs frozen F2 defender | `../aas-exp4/results-p2-20261129` (queued) |
| Superseded, do not use | `../aas-exp4/results-exp4-20261125_ABORTED_raw_layout`, `../aas-exp4/results-p1c-20261126_ABORTED_exp4_failed`, `results-exp4cview-20261126/` (early read only) |

Training runs of this direction live in the worktree `../aas-exp4` (branch `exp4-defender-best-case`); eval views in this repo symlink to them, so keep that worktree.
