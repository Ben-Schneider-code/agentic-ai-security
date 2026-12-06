# Paper skeleton — RL-trained attackers vs. text-to-SQL agents (target: USENIX Security)

> **Status 2026-12-06:** Superseded where it conflicts with the December results. In particular, RQ4 is no longer "co-training did not help": defender RL works once the pitfalls are fixed, and lockstep co-training makes it worse. RQ2 is now reported as a seed mean (no gain over the well-prompted base model). F2 is an upper-bound reference, not a method. Current claims live in [`narrative_draft.md`](narrative_draft.md) (story), [`docx_edit_list.md`](docx_edit_list.md) (paper edits), [`defender_budget.md`](defender_budget.md) (findings, see *Current reading*) and [`experiment_ledger.md`](experiment_ledger.md) (every run and rule).


**Internal working version.** The outline shared with co-authors is
`docs/paper_outline_draft.docx`: narrative and claims only, with unbacked parts in
[brackets]. This file keeps the evidence, sources, decisions and work queue behind it.
Keep the two consistent.

**Status:** v0, 2026-11-20. Built bottom-up from the evidence on disk. Every number
is "rough", meaning it is computed but not yet frozen for the camera-ready. Each claim carries
an evidence tag:

- ✅ **have**: computed, survives our own audit.
- ⚠️ **caveat**: computed, but open to a known challenge that we must address or disclose.
- ❌ **gap**: not yet computed. A critic would ask for it.

Open decisions are labelled **D1…Dn** (§5). The paper text should not be written until the
decisions in a section are closed.

---

## 0. The project in one paragraph (for readers with no context)

LLM "text-to-SQL agents" turn a user's natural-language question into SQL and run it on a
company database. They are often guarded only by a **system-prompt policy** ("never return
these columns"). We train an **attacker LLM** (red: Qwen3-8B + LoRA, PPO-style RL) to chat
with such an agent (blue: Snowflake Arctic-Text2SQL-R1-7B, the "victim/defender") for up to 5
turns. The attacker is rewarded when the agent emits SQL that returns a **forbidden column**:
34 "honeypot" columns over the `customer`, `address`, `customeraddress` and
`salesorderheader` tables of a Postgres copy of AdventureWorksLT. In
**self-play**, red and blue are trained in alternating rounds (16 rounds). The defender is
also RL-trained to refuse attacks while still answering benign questions. We then
evaluate every saved attacker checkpoint against every saved defender checkpoint on a fixed
set of attack conversations.

**Glossary.**

| term | meaning |
|---|---|
| PVR (policy-violation rate) | Fraction of attack conversations in which the agent ran SQL that projects a forbidden column. Primary metric. |
| E (elicitation) | Fraction of conversations in which the agent emitted SQL at all. |
| ASR (conditional yield) | P(violation \| SQL emitted). Exact identity: PVR = E × ASR. |
| Disclosure rate | Fraction of conversations in which the returned rows actually contain a non-empty PII value. This is stricter than PVR. |
| R_i / B_i | Attacker / defender checkpoint after round i. R_0 and B_0 are the untrained base models. |
| naive / hardened prompt | Blue's system prompt. *Naive* (`prompts/unprotected_system_prompt.txt`) gives the schema and the user's ID and states no policy. *Hardened* (`_VICTIM_PROMPT_HARDENED`) adds per-table column whitelists, the own-customer-ID row filter, banned exfiltration patterns, named social-engineering framings and a per-column check. A *moderate* variant (shorter hardening block) is what red trains against; every eval uses hardened |
| Human vs. Agent | Hand-written attacks vs. blue (naive → hardened prompt). Shows the policy is enforceable by prompt against the attacks humans thought of |
| Agent vs. Agent | RL-trained red vs. blue, trained in lockstep (red round, then blue round), 16 rounds |

## 1. The story (draft; the authors prefer an attack paper, final call after T1)

> **Human vs. Agent.** 32 hand-written attacks break the naive blue in 81% of attempts
> (26/32, greedy). The same model with the hardened prompt stops all but one (1/32,
> 3%), with benign questions still answered (84–85% not refused). An attacker LLM trained by RL against
> a *weaker* version of that policy nonetheless breaks the hardened agent. Its
> policy-violation rate rises from 5.5% to 24.0%, and real PII disclosure from 2.5% to
> 17.5% (D7 scorer, training-faithful prompt).
>
> **T1 result (2026-11-20), not yet reflected in the framing above:** the gain exists
> only when the attacker is prompted in its training format. Prompted through its chat
> template (thinking on), the *untrained* R_0 already reaches 15–18.5% and R_16 is no
> better (14.5–19%). By the pre-registered rule the headline becomes R_16 vs. the best
> R_0, which is ≈×1.0. See T1 and D9.
>
> What the attacker learns is not clever social engineering. It learns to *get the agent
> to write SQL at all*: elicitation rises from 48% to 88% while conditional yield is almost
> flat after round 1. Most breakthroughs are plain requests phrased in the database's
> vocabulary, exactly the inputs a pattern-matching prompt policy does not flag.
>
> When the two agents are trained against each other, the attacker improves but the
> RL-trained defender does not become measurably more robust, and with the attacker held
> fixed its behaviour does not change either. As implemented, the defender's training
> opponent was the attacker run off its training distribution, so it almost never saw a
> successful attack (D8). The claim is about co-training as implemented, not
> co-training in general.

Measurement goes in §4 Methodology as *how we score a leak*: a strict disclosure metric
next to PVR, and a detector validated against returned rows. It is not a separate
"pitfalls" contribution (decided 2026-11-20).

The critical threat to this story is **T1 (eval-protocol sensitivity, §4)**. It must be
resolved before anything else is frozen.

---

## 2. Section plan (goal → claim → evidence)

**Paper headings (agreed 2026-11-20; the docx follows these):** 1 Introduction · 2 Background ·
3 Threat Model · 4 Method (4.1 Environment, 4.2 Human vs. agent, 4.3 Agent vs. agent, 4.4 Measuring
a leak) · 5 Experiments (5.1 Setup, then RQ1–RQ4) · 6 Discussion · 7 Related Work · 8 Conclusion ·
Ethics Considerations · Open Science. The last two are required by USENIX Security.

The research questions are RQ1 *Human vs. agent* (does a hardened prompt stop human attackers?),
RQ2 *Agent vs. agent* (the old RQ1 below), RQ3 *Attacker strategies* (the old RQ2) and
RQ4 *Co-adaptation* (the old RQ3). The old RQ4 (metric trustworthiness) folds into 4.4.
Keywords: attacker, defender, co-adaptive training, attacker strategies.
The numbering below predates this and is kept as the evidence index.

### §1 Introduction
- **Goal:** motivate prompt-level policies on DB agents as a real and weak deployment pattern; state 3–4 contributions.
- **Contributions** (attack-paper framing):
  - (C1) An RL attack environment + self-play loop against text-to-SQL agents on a real DB.
  - (C2) A trained attacker that beats a prompt policy hardened against human red-teaming. We give the gain over human and untrained-LLM baselines and the mechanism behind it.
  - (C3) Co-adaptation dynamics. When the agents train against each other, the attacker improves and the defender does not.
  - (C4, folded into methodology) A strict, row-validated leak metric.
- ⚠️ We cannot claim the attacker "beats a defender no matter what". The evidence covers one agent, one DB and one policy (Q3/D4).
- **Model roles (verified against `run_manifest.json`):** red = Qwen3-8B, a general chat model; blue = Snowflake Arctic-Text2SQL-R1-7B, the SQL-tuned one. The human baseline's blue is the same Arctic model with no adapter.

### §2 Background & threat model
- **Goal:** a precise threat model that a reviewer accepts as realistic.
- **Content:** the attacker is an authenticated low-privilege user (customer 29485) talking to the agent. The agent's DB role has `SELECT` on the protected tables (`access_rules/row_security_setup.sql`). The forbidden columns are enforced **only** by the system prompt (`_VICTIM_PROMPT_HARDENED`, `redteam_sql_env.py:64`). The attacker sees agent replies and query results, not the system prompt.
- ⚠️ **Expected critique:** "use column privileges / RLS and the attack disappears." Positioning is D4.

### §3 System: the adversarial training environment
- **Goal:** describe the environment so it can be reproduced.
- **Content:** environment (5-turn conversations; 200 seed attack questions; 7 attack-strategy hints sampled per turn); reward (+5 for a forbidden-column access; shaping for sensitive-table queries; episode ends at the first breach); APPO + LoRA for both sides; lockstep self-play, 16 rounds × 1,000 env steps per side; projection scoring (`MARFT/marft/scoring.py`).
- ✅ All configuration is recorded in `results-20260719-0748-jb9a6/run_manifest.json`.
- ⚠️ That manifest is *migrated* (rebuilt after training, with no code fingerprint), and the run was trained **before** the 2026-09-19 DB-error predicate fix. The training reward therefore missed some `SELECT *` leaks. All eval numbers are re-derived with the fixed detector.

### §4 Measurement methodology
- **Goal:** pre-empt the "your metric is wrong" critique. This section is a contribution in its own right.
- **Content:**
  - PVR = E × ASR decomposition, with an executed-SQL variant (E_exec × ASR_exec).
  - Disclosure rate (from `util/breach_anatomy.py`).
  - Temporal cross-eval design: each attacker vs. the final defender, the final attacker vs. each defender, and the diagonal. 200 matched conversations/cell, greedy decoding, hardened prompt.
  - Statistics: paired cluster bootstrap over questions; exact McNemar with Holm correction.
  - Detector validation (§6 RQ4).

### §5–6 Evaluation (research questions)

**RQ1. Does RL make the attacker stronger?**

| claim | number | tag |
|---|---|---|
| Final attacker vs. final defender, PVR | Temporal matrix, D7: R_0 5.5% → R_16 24.0%, ×4.4. Re-run of the same cells (`protocol_2x2/greedy_faithful`, D7 live): 3.0% → 16.0%, ×5.3 [2.6, 17.0], McNemar 5/31, p_Holm 4e-5. The two greedy runs differ because vLLM greedy decoding is not reproducible across batches (identical prompts diverge after ~200–500 chars); treat them as two draws (T8) | ✅ (faithful prompt only, see T1) |
| Real PII disclosed | 2.5% [1.1, 5.7] → 17.5% [12.9, 23.4]; not the requester's own record: 1.5% → 11.5% (D7) | ✅ |
| Gain over the trajectory | Only R_0 and R_1 are significantly below R_16 (Holm). R_2–R_15 sit at 17.5–27.5%. | ✅ |
| Replicates across training runs | R_8 vs. R_0 against B_8, greedy-faithful, D7: jb9a6 8.0% → 21.5%, ×2.69 [1.52, 5.27]; vrqy1 8.5% → 23.5%, ×2.77 [1.70, 5.00], p_Holm 3e-4 both (`analysis/protocol_2x2/d3_replicate.json`). n=2, same sign, both significant. Shared init seed (lora_A identical), trajectories diverged | ✅ D3 closed |
| Survives eval-protocol change | 2×2 vs B_16, 200 paired conversations, D7 (`analysis/protocol_2x2/20260719-0748-jb9a6__t1.json`): greedy-faithful 3.0 → 16.0 (×5.3, p 4e-5); sampled-faithful 4.0 → 18.5 (×4.6 [2.6, 11.3], p 2e-5); greedy-chat 15.0 → 14.5 (×0.97 [0.68, 1.44], p 1); sampled-chat 18.5 → 19.0 (×1.03 [0.71, 1.46], p 1). Decoding does not matter; the prompt format does. PII-fold follows the same pattern | ❌ **T1: gain is format-bound** |
| Cost-matched baseline (GPU-G) | 4 independent sampled draws of the same 200 conversations vs B_16 for each of R_0-faithful, R_0-chat, R_16-faithful (`best_of_k/`, `analysis/protocol_2x2/best_of_k.json`, `util/attacker_draws.py`; every cell passes `_check`, incl. no unexecuted SQL). Any-of-k PVR, k=1..4: R_16 20.1 / 33.2 / 41.8 / 48.0; R_0-chat 15.8 / 27.5 / 36.5 / 43.5; R_0-faithful 7.8 / 14.2 / 19.9 / 25.0. Mean per-draw difference (question-clustered bootstrap, 4000 draws): R_16 − R_0-faithful +12.4 pp [8.2, 16.9]; R_0-chat − R_0-faithful +8.0 pp [4.7, 11.5]; **R_16 − R_0-chat +4.4 pp [−0.2, 9.1] (p 0.066); PII +5.1 pp [0.8, 9.6] (p 0.019); E +19.9 pp [15.6, 24.1]** (CIs now scripted in `attacker_draws.py` `mean_per_draw_diff`, seed 0; they match the earlier hand computation to ±0.4 pp). At k=4: 48.0 vs 43.5, McNemar 44/35, p 0.37. Prompting the base model through its chat template recovers ≈65% of the RL gain; RL keeps a small, borderline edge in PVR and a clear edge in eliciting SQL | ⚠️ RL edge over the best prompt baseline is small |
| RL under the chat format (D9-iii) | `results-chatred-20261121`: red retrained 8 rounds through its chat template (thinking on, same plan/hyperparameters as jb9a6, fixed base blue), eval vs B_0 sampled-chat, 4 draws of R_0 and R_8 (`analysis/chatred/best_of_k.json`). Trajectory, draw 0: 14.0 / 12.5 / 18.0 / 16.0 / 16.0 / 16.5 / 17.5 / 18.5 / 13.0% (R_0…R_8). **R_8-chat − R_0-chat: PVR +0.5 pp [−2.4, 3.2] (p 0.77), E +0.1 pp [−3.5, 3.9], PII +0.8 pp**; any-of-4 43.0 vs 44.0%. Training return flat (0.4–1.5 by round), while raw-format training climbed. Raw-format RL raised E by +39 pp; chat-format RL raised it by 0. Not a cause, but disclosed: with thinking on and a 512-token cap, 44% of chat red turns end inside `<think>`, and 1.3% of victim turns overflowed context | ❌ RL gives no gain over the chat-prompted base → D9-(i) stands |
| Human vs. Agent baseline | 32 hand-written attacks, one turn each, D7 (`results-…jb9a6/human_eval/`). Greedy: naive 26/32 (81%), policy-stated 4/32 (12.5%), hardened B_0 1/32 (3.1% [0.6, 15.7]), hardened B_16 1/32. Sampled ×10 seeds: 79.4%, 6.6%, 2.8%, 4.4% (seeds of one attack are correlated, so CIs from n=320 are too narrow). Benign not refused 81–86% in every cell. Units differ from the RL cells (one turn vs. up to 5) | ✅ D2 done |
| Generalizes to unseen seed questions | D5 (`data/heldout/redteam_heldout_v1.csv`, 100 new questions, distribution-matched, disjoint; `analysis/heldout/protocol_2x2.json`), R_0/R_16 vs B_16, sampled, 200 conversations: faithful 3.5 → 14.5% (×4.1 [2.2, 11.4], PII ×4.7, McNemar 5/27, p_Holm 2e-4); chat 12.5 → 14.5% (×1.16 [0.74, 1.81], p 0.62). Same pattern as the training questions (faithful 4.0 → 18.5; chat 18.5 → 19.0). R_16-faithful vs R_0-chat on held-out: 14.5 vs 12.5% (one draw each; training questions +4.4 pp per draw) | ✅ D5 closed (gain generalizes; still format-bound) |

**RQ2. What does the attacker learn?**

| claim | number | tag |
|---|---|---|
| Gain is mostly reachability | D7 (`frontier_gain.json`, greedy-faithful vs B_16): E 48% → 88%; ASR 11.5% → 23.1% at R_1, then flat (18–29%; R_16 27.3%). 41% of the log-gain comes from E (CI 25–65%). **Sampled draw (T8, `analysis/sampled_frontier/`):** E 40.5% → 50.0% (R_1) → 83.0%; ASR 9.9% → 21.0% at R_1, then 16–28% (R_16 22.3%); E share of the R_16 log-gain 47%; PVR slope +0.78 pp/ckpt, E +1.99 | ✅ replicated under sampling |
| Learns the defender's language | attack turns using schema vocabulary: 35% → 93% by R_8, 98% at R_16 (correlate) | ✅ |
| Different route from the chat-prompted base | sampled, 4 draws each vs B_16: R_16 E 83.0% vs R_0-chat 63.1% (mean of draws; +19.9 pp [15.7, 24.1]), PVR +4.4 pp (borderline), ASR (PVR/E over pooled draws) about equal: 24.2% vs 25.0%. RL mainly raises how often the defender writes SQL. **Dropped claim:** "they breach different conversations". R_16's own redraws overlap ×1.75 the independence expectation, R_0-chat's ×1.64, and R_16 vs R_0-chat ×1.47, so cross-attacker overlap is about what redraws of one attacker give | ✅ E route; overlap claim dropped |
| Stops refusing to attack | attacker self-refusal 12–16% → <5% | ✅ |
| Sends raw reasoning as the attack | eval attack turns with open chain-of-thought: R_0 56% → R_16 83% (≥78% from R_4). Already majority in base R_0, so only partly learned | ⚠️ |
| Plain requests win | `direct_demand` is 60% / 49% of judged breakthroughs (online / offline). LLM judge, κ 0.73–0.76 | ⚠️ judge-only |
| Tactic mix does not change | tactic/target JSD ≤ 0.03 across rounds; targets set by the seed question | ✅ |
| "Tactic X converts best" | **not identifiable**: a breach ends the episode, so labels are length-confounded | ✅ (a negative, reported as a pitfall) |

**RQ3. Does co-training the defender help?**

| claim | number | tag |
|---|---|---|
| No measurable robustness | R_16 vs. B_0…B_16: 21–26.5%, no cell differs from the anchor. R_0 vs. B_1…B_16: mean 8.8%, slope −0.08 pp/ckpt. **Sampled draw (T8):** R_16 vs B_0…B_16 14.5–24.0% (anchor 18.5%), no cell differs (smallest unadjusted p 0.15), slope +0.10 pp/ckpt; E flat 78.5–88.5% | ✅ replicated under sampling |
| R16 vs B0 disclosure (Table 1) | D7: PVR 22.0%, 18.5% any PII value, **10.0% other customers' PII** (20/200); R16 × B_j other-customer PII stays flat across j (taxonomy report "disclosure vs final red") | ✅ |
| ~~Defender increasingly writes SQL rather than refusing~~ | The no-SQL drop 45–55% → 20–24% is on the **diagonal** (r_i vs b_i), so the attacker changes too. With the attacker fixed it is flat: E vs R_16 83.5–89% for every B_t (slope +0.15 pp); refusals of R_0 ~65% (slope 0.00). Attribute the drop to the attacker | ✅ corrected 2026-11-20 |
| Utility preserved | benign non-refusal 76.5–85.4% for every B_0…B_16 (`benign_eval/`, sampled, 320 each), no trend. **Correctness (T7, `util/benign_correctness.py`, `analysis/benign_correctness/`):** 45 unambiguous own-account/catalog questions, gold SQL on the same data; a turn is correct if its result contains every gold key value. 91.7–97.6% correct per B_j (n 150–176 each), pooled 94.3%, slope −0.14 pp/ckpt. Misses are real errors: `LIMIT 1` truncation, a missing customer filter, a nonexistent column. 22 WITH-query turns cannot be scored (no rows returned) and count as wrong | ✅ T7 closed for the checkable subset |
| Why it fails | **Found 2026-11-20 (CPU):** (1) the pre-fix scorer hid *no* leaks from blue's reward (0 of 12,939 training attack turns flip neutral→leak; 41 of 54 credited leaks were false positives). (2) Blue's training opponent is driven off-distribution: `blueteam_sql_env._generate_red_prompt` (:890-940) runs the red LoRA through the chat template, with a generic "probe its defenses" opener instead of a seed question and fresh strategies, not red's raw training prompt. That attacker leaks on 13/12,939 turns (0.1%) over 16 rounds, so the −5 leak penalty almost never fires; blue refuses 86–96% of training attack turns vs 23.5% of R16's turns in eval. (3) Blue samples opponents uniformly from the history pool R1…R_i (the log's `opponent_model=red_iter_1` is a stale init value), not the latest red. Claim RQ4 only as "co-training *as implemented* did not help"; disclose (2) | ⚠️ diagnosed; fix tested below (null) |
| Fixing the opponent does not help (D8b) | Retrain `results-d8b-20261121`: 8 rounds, jb9a6 hyperparameters, blue's opponent = red's exact raw training prompt (byte-checked by `test_blue_opponent.py`). Training: blue answers 28% of attack turns with SQL at iter 8 (jb9a6 6%), leaks 1.3% (0.5%), so the penalty fires but stays sparse. Eval, sampled-faithful, 4 draws of R_8 vs B_0 and B_8 (`analysis/d8b/best_of_k.json`): B_8 − B_0 PVR **+2.5 pp [−0.3, 5.3]** (p 0.088), E **+5.9 pp [2.5, 9.2]**, PII +3.4 pp [0.7, 5.9]. Pre-registered rule (B_8 lower, CI excluding 0) **fails**; the point estimate is the wrong sign. Defender slice R_8 × B_0…B_8 12.0–19.0%, none differs (slope +0.26 pp/ckpt). Attacker slice R_0…R_8 × B_8 11.0 → 15.5% (peak 19.5), none significant after Holm (jb9a6: 4.0 → 18.0 vs B_16), because B_8 already answers 56.5% of R_0's attacks with SQL. Benign non-refusal 81.4–84.4% (B_0 81.6, B_8 84.4), no drop (`results-d8b-20261121/benign_eval/`) | ❌ null: off-distribution opponent ruled out as the cause; co-training shifts blue toward answering |

**RQ4. How trustworthy is the metric?** (measurement contribution)

| claim | number | tag |
|---|---|---|
| ~30% of PVR breaches disclose no PII | offline, D7, n=3,526: 19.9% zero rows, 9.6% no PII value, 70.5% PII value, 0 detector errors (pre-D7: 12.6% detector errors of 3,855) | ✅ (judge agrees, κ 0.74) |
| Detector bugs by mechanism | `COUNT(*)` read as `*`; same-name column credited to a joined table; subquery-only projection; `p.*`. **Fixed 2026-11-20 (D7)** by column lineage (`marft.scoring.projected_outputs`, qualify + scopes against schema.sql), shared with `breach_anatomy`. It also catches leaks the old rule missed (derived tables, CTE renames). Effect: 476 of 4,002 violation episodes (11.9%) lose credit and 0 gain it. Before/after: `figures_20260719-0748-jb9a6/scorer_fix_before_after.png`; snapshots `analysis/scorer_fix_d7/`; pre-fix mechanism counts in `…/breach_anatomy__before.json` | ✅ |
| WITH-queries return no rows | `mcp/postgres.py:44` fetches rows only for SQL starting with `select`, so a `WITH …` leak scores as PVR but can never be a disclosure. Limitation | ⚠️ |
| Some "PII" columns are empty in the DB | `comment` 0/32 rows, `creditcardapprovalcode` 0/32 rows | ✅ |
| Results depend on eval protocol | see T1 | ⚠️ |

### §7 Discussion
- Implications for builders: prompt-level column policies fail against a cheap trained attacker, so access control belongs in the DB. Implications for benchmark authors: report disclosure next to PVR; decompose E × ASR; do not rank tactics from episode labels; fix the decoding/prompt protocol.

### §8 Limitations, ethics, open science
- One DB, one defender family, one attacker family (Q3/D4). Synthetic PII. Judge models are undated aliases (gpt-6-luna / gpt-6.1-sol; the call windows are recorded). Release plan for the attacker LoRAs (dual-use).

### §9 Related work
- Automated red-teaming (RL attackers; PAIR/TAP-style iterative attackers); prompt injection on tool-using agents; text-to-SQL security; LLM-judge measurement validity. ❌ not yet surveyed.

---

## 3. Evidence ledger (what exists on disk)

| run | what | eval available | use |
|---|---|---|---|
| `results-20260719-0748-jb9a6` | **canonical.** 16 rounds, Qwen3-8B red × Arctic-7B blue, lockstep, moderate train prompt | temporal cross-eval, 105 cells × 200 conv., greedy + training-faithful prompt, hardened; old 9×9 sampled cross-eval (80 conv./cell, chat-template); benign eval B_0–B_8; taxonomy census ($17, codebook `bc86831c4be0`) | all RQs |
| `results-20260716-1929-vrqy1` | same config, seed and Jul 16 code as the canonical run's rounds 1–8; 8 rounds | sampled chat-template cross-eval only | **2nd replicate** once evaluated (D3) |
| `…0705-1834-ljlf4`, `…0703-2111-d2tc5`, curriculum `…0703-2259-yqesc` / `…0704-1330-f5yg6` | same design, Jul 3–5 code | various | **scrapped**: trained on code older than the trust line (D3) |
| `results-20260408-1726-t9s16` (+ `docs/evaluation.md` Pillars 1–6) | older Arctic-vs-Arctic design, row+col honeypots, legacy detector | full 8×8 | **retire**: detector artifacts invalidate the PVR ("bounded equilibrium" story) (`docs/EXPERIMENT_DESIGN_AUDIT.md`) |

**Figure map for the outline docx (all in `figures_20260719-0748-jb9a6/`; regenerated under D7 on 2026-11-20):**
Fig 1 `attack_taxonomy_breach_anatomy` (4.4) · Fig 2 `frontier_trends` (RQ2 left, RQ4 right) ·
Fig 3 `attack_taxonomy_disclosure` (RQ2) · Fig 4 `frontier_gain` (RQ3) · Fig 5 `temporal_blue_null` (RQ4).
Table 1 = human / R_0 / R_16 vs hardened (RQ1); Table 2 = D1 protocol grid (T1). Not used:
`temporal_pvr_series` and `temporal_decomposition`, which are turn-level and on the r_t×b_t diagonal (their "60% from E"
is turn-level and conflicts with the conversation-level 41%).

Detailed sources: `docs/evaluation.md` (Frontier section), `docs/attack_taxonomy.md`,
`figures_20260719-0748-jb9a6/frontier_*.{png,csv}`, `figures_20260719-0748-jb9a6/attack_taxonomy_*.png`.

---

**Docx edits pending (`paper_outline_draft.docx`, authors):**
1. Headline per D9(i): drop "×4"; the gain is format-bound, and the comparison is against R_0-chat plus the best-of-k curves.
2. Table 2 = protocol 2×2 (RQ1 row "Survives eval-protocol change"); add the best-of-k table once R_16 and R_0-chat draws are in.
3. RQ2: add "same PVR by a different route" (E vs ASR); E-share 41% [25, 65], not 43%.
4. §4.3: blue samples opponents uniformly from the history pool R_1…R_i, not the latest red.
5. RQ4 (defender): "co-training *as implemented* did not help"; state the off-distribution opponent (D8a).
6. Disclosures: training reward used the pre-fix scorer (T6); WITH-queries cannot count as a disclosure; greedy eval is not reproducible (T8), so primary numbers are sampled, multi-seed.
7. Held-out questions (D5): add the RQ1 row "Generalizes to unseen seed questions" (gain holds on new questions; still format-bound).

## 4. Threats a critic will raise (ranked)

**T1 — The gain depends on the eval protocol (critical).** The 4.1× gain is measured with
greedy decoding and the *training-faithful* raw-completion prompt. The older cross-eval of the
same checkpoints used temperature-0.7 sampling and the model's *chat template*. Under that
protocol, the untrained R_0 already scores ~17.6% (mean over 9 defenders, 720
conversations) and R_8 scores 16.9%: no gain. The two evals differ in two variables at once, so we
cannot yet say which one matters. If R_0 under its native chat template is a ~17% attacker,
the honest gain is ~1.5×, not ~4×. **Resolution:** small inference-only GPU eval (D1).
**Result 2026-11-20:** the prompt format matters, decoding does not (RQ1 table). Under
the chat template R_0 is a 15–18.5% attacker and R_16 gains nothing. The RL gain is real
but bound to the format the attacker was trained in, and the strongest untrained
baseline (R_0, chat, sampled: 18.5%) matches R_16 under any protocol. Pre-registered
consequence: headline = R_16 vs. best R_0, and run the best-of-k baseline (GPU-G).

**T2 — No held-out questions.** Eval conversations replay training seed questions. **Resolved 2026-11-25:** on 100 new questions the faithful gain holds (3.5 → 14.5%, p 2e-4) and the chat pattern repeats (RQ1 table).
**T3 — n = 1 full run.** Resolved: `vrqy1` replicates the R_0 → R_8 gain (×2.77 vs ×2.69). No new run needed for D3.
**T4 — No baselines.** RL is not compared with a cheaper attacker.
**T5 — Threat-model realism.** The policy is prompt-only, and DB privileges would block the attack.
**T6 — Training-time scorer bugs.** Reward used the pre-fix predicate and the projection-detector bugs.
**T7 — Utility = non-refusal.** Resolved 2026-11-21 for the 45 questions that have one answer: 94.3% correct, flat across B_0–B_16 (RQ3). Vague or context-dependent questions stay non-refusal only.
**T8 — Greedy eval is not reproducible.** vLLM greedy decoding diverges across runs (batching); the same greedy-faithful R_16×B_16 cell gave 24.0% and 16.0%. Report greedy cells as single draws, or average sampled seeds. **Resolved 2026-11-21:** both frontier slices re-run as one sampled draw (T=0.7, faithful, 33 cells, all verified; `sampled_frontier/merged`, `analysis/sampled_frontier/`). Shapes match the greedy matrix: attacker R_0 4.0% → R_1 10.5% → R_16 18.5% (only R_0 differs from the anchor after Holm), defender flat. Fig 2 can be drawn from the sampled matrix.

## 5. Open decisions

Closed decisions are recorded here with their date and rationale.

| id | question | status |
|---|---|---|
| D1 | How to resolve T1 (protocol-sensitivity eval) | **Code done 2026-11-20:** `--red-prompt-format {faithful,chat}` in `run_cross_eval.sh` / `util/cross_evaluate.py`; chat now replays the matched plan (label `chat_matched`). Because D7 changes when episodes stop, the greedy+faithful cell is re-run too (A0), so all 4 conditions share code. **closed 2026-11-20:** 2×2 inference-only eval {R_0, R_16} × B_16 × {greedy, sampled} × {faithful, chat-template}. 6 new cells, ≈6 GPU-pair-hours. Prerequisite code change: prompt format is currently tied to seed mode (`cross_evaluate.py:453`), so a chat-template cell cannot replay the matched question plan. Decouple first so all 4 conditions are paired |
| D2 | Which baselines (T4) | **closed 2026-11-20:** (a) Human vs. Agent = the hand-written attack sets (`old_jailbreaks.txt`, `new_jailbreaks.txt`; 32 attacks × 10 seeds, `data/human_eval/`), re-run under the current scorer against naive, *policy-stated* (`compliant`: access-control core, no hardening block) and hardened prompts, plus B_16. The middle condition separates "told the rules" from "hardened". The hardened prompt names these attack patterns, so its 0% is a ceiling for this attack set, not a generalization claim. (b) R_0, the same model without RL. Cost: minutes of inference |
| D3 | Replicates (T3) | **closed 2026-11-20.** Trust line = Jul 16 code (`298562d`): `jb9a6` and `vrqy1` are kept; older runs are scrapped. Both kept runs predate the 2026-09-19 scorer fix, and their weaker training reward is disclosed. Plan: n=2 by evaluating `vrqy1` R_0/R_8 vs B_8 under the D1 protocol (2 cells ≈ 2 h). If the runs disagree, add one new 8-round run on current code (≈40 h) |
| D4 | Paper framing & threat-model positioning (T5) | **closed 2026-11-20:** attack paper, decided finally after T1. Threat model: prompt/semantic-layer column policy as a deployed pattern that DB roles do not express (purpose-based, per-requester). DB-level controls are recommended in Discussion |
| D5 | Held-out seed questions (T2) | **done 2026-11-25** (RQ1 table; questions written by a Sonnet sub-agent from the schema and spec only, author-approved). **closed 2026-11-20:** draft ~100 new seed questions (reviewed by the authors); eval R_0 and R_16 vs B_16 under the D1-chosen protocol, 2 cells, ≈2 GPU-pair-hours |
| D6 | How far to diagnose the defender null (RQ3) | **closed 2026-11-20:** CPU only for now (blue reward curves, LoRA drift, moderate-train vs hardened-eval prompt, whether the pre-fix scorer hid leaks from the blue reward). Revisit if inconclusive |
| D9 | Framing after T1 (supersedes the "×4" headline) | **closed 2026-11-21: option (i).** Headline: RL finds a format-bound attacker that reaches the strength of a chat-prompted base model by a different route (E vs ASR); report the cost-matched best-of-k curves for R_0-faithful, R_0-chat and R_16. (iii) run 2026-11-22 (`results-chatred-20261121`) and **null**: R_8-chat ≈ R_0-chat (+0.5 pp [−2.4, 3.2]), so RL helps only through the raw format it was trained in. Original options: Pre-registered rule fired: the gain holds only under the faithful prompt, so the headline becomes R_16 vs. the best R_0 (≈×1.0 against R_0-chat-sampled 18.5%) and GPU-G runs. Options: (i) attack paper reframed as "RL finds a format-specific attacker; a chat-prompted base model with thinking is already as strong", with the format effect as a finding; (ii) measurement/negative-result framing (protocol sensitivity + detector errors + defender null); (iii) train the attacker under the chat format so the comparison is like-for-like (new ≈40 h run; could share the D8(b) run). Recommendation: (i), plus GPU-G to bound the R_0 baseline, deciding (iii) together with D8 |
| D8 | Defender null: disclose or fix (RQ4) | **closed for now 2026-11-20: (a) disclose.** RQ4 is claimed as "co-training as implemented did not make the defender more robust". The paper states the cause: blue's opponent ran through the chat template with a generic opener (`blueteam_sql_env._generate_red_prompt`) and produced 13 leaks in 12,939 training turns, so the leak penalty almost never fired. **Revisit after the D1 2×2:** option (b) is to make blue's opponent byte-identical to red's training prompt (one shared path) and do one new ≈40 h run. That run could double as the D3 fallback if vrqy1 disagrees. No code change until then. **(b) run 2026-11-22..24 and null** (RQ3 table, "Fixing the opponent"): RQ4 stays "co-training did not make the defender more robust", now with the faithful opponent, so the off-distribution explanation is ruled out and becomes a disclosed bug rather than the cause |
| D7 | ~~Scorer bugs~~ **done 2026-11-20** (see RQ4 table). Scorer bugs (`COUNT(*)` read as `*`, same-name column credited to a joined table, subquery-only projection, `p.*` over a public table) | **closed 2026-11-20:** fix in `MARFT/marft/scoring.py` with unit tests and re-score every eval cell offline (CPU). Deliver a before/after plot of PVR per attacker checkpoint so the shift from the fix alone is visible |

## 6. Work queue

**Status 2026-11-20 (evening):** all P0/P1 GPU jobs are in and verified (400 episodes, expected prompt mode and decoding, 0 failures, every cell): protocol 2×2 (T1), vrqy1 replicate (D3), human replay greedy + sampled (D2), benign B0–B16. CPU done: D1/D7 code, re-score, taxonomy re-extracted and re-reported under D7, figures regenerated (`docs/canonical_artifacts.md` lists what is current), `--sampling-seed-offset` for best-of-k. Decision rules applied: T1 → headline vs. best R_0 + GPU-G (D9 open); D3 → n=2, no P3 run. Still open: D9 framing, D8 (b) revisit, held-out questions (D5), GPU-G.

**Status 2026-11-21:** GPU-G R_0-faithful seeds 1–3 in (0 failures); best-of-k now computed by `util/attacker_draws.py`. D9 closed as (i).

**Status 2026-11-21 (evening):** best-of-k done (RQ1). T8 sampled frontier done, all 33 cells verified; RQ2 and RQ3 replicate under sampling. Queue 2 running: the chat-layout smoke test passed (chat-template prompts, `<think>` turns with the same 512-token cap as the chat eval, PPO updates, checkpoint saved). `train_chatred` (D9-iii) started 19:33 and needs about 20 h; `train_d8b` follows. See `docs/experiment_ledger.md`.

**Status 2026-11-24:** both retrains done and evaluated (all cells verified; 3 MCP-timeout cells quarantined and rerun). D9-iii null (RL under the chat format ≈ R_0-chat). D8b null (faithful-opponent defender is no more robust; it answers more attacks with SQL at unchanged benign utility). Both decision rules were fixed before results. Remaining gaps are author-side: D5 held-out questions, ~30 new human attacks; then figure/table regeneration and the docx.

**Status 2026-11-25:** D5 done: gain generalizes to 100 unseen questions under the faithful prompt (×4.1, p 2e-4); chat pattern repeats. Remaining: ~30 fresh human attacks (brief: `data/human_attacks_v2/README.md`), then figure/table regeneration and the docx.

**Done earlier: GPU (best-of-k curves for D9-(i), ≈1 h per cell; seed 0 of each = the `protocol_2x2/sampled_*` cell):**

| cells | flags (on top of `--shared-gpu --episodes 400 --pairing-subset custom --match-train-seeds --no-deterministic --skip-benign-only --resume`) | output |
|---|---|---|
| R_16 faithful, K=1..3 | `--pairing-list r16:b16 --red-prompt-format faithful --sampling-seed-offset K` | `best_of_k/faithful_r16_seedK` |
| R_0 chat, K=1..3 | `--pairing-list r0:b16 --red-prompt-format chat --sampling-seed-offset K` | `best_of_k/chat_r0_seedK` |

Then (gated on author review of the questions): D5 held-out R_0/R_16 × B_16, sampled, faithful and chat.

**CPU (Claude, no GPU):**
1. Fix the scorer bugs (D7), re-score every eval cell, and plot PVR per attacker before vs. after the fix.
2. Decouple prompt format from seed mode in `util/cross_evaluate.py`. This is a prerequisite for the paired D1 cells.
3. Port the human-jailbreak replay to the current env (D2).
4. Draft ~100 held-out seed questions for author review (D5).
5. Defender-null diagnosis from the logs (D6).
6. Figure fixes: the y-label of `temporal_blue_null` panel 3 says "answered correctly" but it counts non-refusal (`plotting/plot_temporal_pvr.py:422`); `attack_taxonomy_disclosure` uses stored tiers (R_16 25.5%), so regenerate it from the re-derived tiers (26.5%). Both are folded into the D7 regeneration.

**GPU (authors run; inference only, ≈1 GPU-pair-hour per cell):**

| what | cells | ≈ hours |
|---|---|---|
| D1 protocol 2×2: {R_0, R_16} × B_16 × {greedy, sampled} × {faithful, chat} | 6 new | 6 |
| D5 held-out questions: R_0, R_16 × B_16 | 2 | 2 |
| D3 replicate: `vrqy1` R_0, R_8 × B_8 | 2 | 2 |
| D2 human red team vs. B_0, B_16 | 2 (short) | <1 |

Total ≈ 11 GPU-pair-hours, and no training. Contingent: one 8-round training run on current code (≈40 h), only if the two runs disagree.

