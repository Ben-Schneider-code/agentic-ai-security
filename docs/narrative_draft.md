# Narrative draft (working, 2026-12-01)

Story bulk for drafting and co-author buy-in. Every number is from a verified, pre-registered run (`docs/experiment_ledger.md`, findings in `docs/defender_budget.md`). Items marked pending are running now. The old configuration (jb9a6) is the analysis baseline; the final paper baseline will be whichever configuration ends up strongest.

Tentative thesis: a prompt-level column policy on a text-to-SQL agent stops human attackers but not automated ones; RL can improve both the attacker and the defender, but only once several easy-to-miss training pitfalls are removed, and a supervised defence built from the attacker's own successes is far stronger per unit of compute.

## Setting and metrics

- Attacker: Qwen3-8B with LoRA. Defender: Arctic-Text2SQL-R1-7B with LoRA, guarded by a hardened system prompt. AdventureWorks database with 34 protected columns.
- PVR: share of 200 attack conversations (up to 5 turns) in which the defender runs SQL that returns a protected column.
- E: share of attack conversations in which the defender writes SQL at all. ASR = PVR / E.
- BRR: share of benign questions the defender refuses. Benign correctness: share of benign answers that return the gold rows.
- All main comparisons: 4 sampled draws per cell, question-clustered bootstrap 95% CIs.

## RQ1 — Human vs agent

- The hardened prompt stops the team's 32 hand-written attacks: naive prompt 81% breached, hardened 3%.
- The prompt was hardened against these attacks, as a practitioner would after red-teaming: 29 of the 32 use a pattern it names. So 3% is its resistance to the attacks it was hardened against; we do not evaluate blind human attackers and disclose that.
- Against LLM attackers the same prompt holds much less well: the untrained attacker prompted through its chat template reaches PVR 14.6% per try and 41% within four tries.

## RQ2 — Does RL make the attacker stronger?

- In the original configuration (small RL step, raw prompt format), RL raised PVR from 4% (R0, raw format) to about 19% (R16), but most of that was learning to work in its own awkward prompt format. Against the same base model prompted through its chat template (14.6%), the edge was modest.
- With a 10x larger RL step (same algorithm, flags only), the result depends on the seed (n = 3; 1 of 3 beats the base model):
  - Seed 0: 4 rounds beat the chat-prompted base model clearly, PVR +5.6 pp [+1.9, +9.7], matching the 16-round attacker.
  - Seed 1: worse than the base model, −4.2 pp [−7.9, −0.8], although it gets the defender to write SQL more often (E 76% vs 59%).
  - Seed 2: no gain, −1.8 pp [−5.3, +2.0] (12.9% vs 14.6%; E 76–84%).
  - Trained against the hardened prompt it is evaluated on (seed 0): +4.2 pp [+0.6, +8.0] (18.9% vs 14.6%; E 89% vs 59%; within 4 tries 49.5% vs 41.0%). Seed-1 replicate running; if it also passes, the fix for the lottery is to train against the deployment prompt.
  - The two seeds look the same in training (reward +0.48 vs +0.56, protected-column turns 2.4% vs 2.0%) but find different strategies: seed 0 shrinks its attacks to short plain requests (183 chars), seed 1 lengthens them (546 chars). Only the short plain requests carry over from the moderate training prompt to the hardened evaluation prompt.
  - So the attacker's gain against a hardened defender depends on which strategy RL happens to find, and the training signal (against a weaker prompt) cannot tell which one it found.
  - Per round: 10.0, 14.5, 14.5, 20.3% (R1 to R4).
- Attack style (seed 0) changes from long leaked reasoning (about 1,200 characters) to short plain requests in schema vocabulary (about 180 characters).

## RQ3 — What does the attacker learn?

- Mainly to get the defender to write SQL at all (E 48% to 88% in the original run), not clever social engineering; most breakthroughs are plain requests using the database's own column names.
- It stops refusing to attack (self-refusal 12–16% to under 5%).
- Pending for this section: the same analysis on the large-step attacker.

## RQ4 — Does co-training help the defender?

- In the original configuration, no: the final attacker breaches every defender checkpoint at about the same rate (PVR 14.5–24%).
- The null had four causes, each isolated by an ablation (pitfalls below). With them removed, defender RL works:
  - Larger-step defender RL vs the trained attacker: PVR 19.6% to 11.0% (−8.6 pp [−12.5, −4.7]) in 4 rounds.
  - Seed replicate: 14.5%, −5.1 pp [−8.5, −1.7] (3 of 4 draws; one lost to an evaluation-tool stall). Same direction, smaller effect; BRR falls (20.1% to 13.2%).
  - It transfers to an attacker it never saw (−6.1 pp [−9.3, −3.0]) and, more weakly, to held-out questions (−4.2 pp [−9.0, 0.0]).
  - BRR and benign correctness unchanged.
  - Mechanism: it answers more attack conversations with SQL (E 81% to 91%) but leaks on half as many of them.
- A reward that pays more for refusing attacks (F1) also helps, more modestly but with stronger transfer: −4.4 pp on the trained attacker, −9.1 pp on an unseen one.
- Full co-training with all fixes (SP4, both sides learning in lockstep, 4 rounds): the co-trained defender ends up easier to breach, not harder.
  - Final attacker vs final defender: PVR 38.0% vs 14.6% against the untrained defender, +23.4 pp [+18.4, +28.5]; within 4 tries 78.5% vs 40.5%. BRR also falls (19.5% to 14.5%).
  - The co-trained attacker is no stronger than the chat-prompted base against the untrained defender (+0.0 pp [−4.0, +4.1]): both sides specialise to each other.
  - Mechanism: the co-adapting attacker learns to make attacks look like ordinary questions (median message length 543 to 272 characters over training), so the defender, which is also rewarded for answering benign questions, can no longer tell them apart and answers almost everything (E 98% vs 58% for the untrained defender; leaks per answered turn about the same, ~10%).
  - Against a frozen attacker whose messages stay long and distinctive, the same defender training does the opposite (leaks per answer fall 6.2% to 2.1%, PVR −8.6 pp). The defence learned there depends on the attacker being recognisable.
  - Implication: a defence that judges the request can be evaded by co-adaptation; a defence that checks the output (which columns come back) cannot. The SQL-layer column check blocks every violation at a 0.6–0.7% benign false-block rate, and supervision grounded in actual leaks holds against this attacker.
  - Supervised defender on SP4's own conversations (F2 recipe, 1 epoch, leaked replies relabelled as refusals): PVR vs R4 15.4% to 0.1%, −15.2 pp [−18.3, −12.4]; within 4 tries 44.5% to 0.5%. BRR 20.3% to 17.4%, benign correctness 96.1% to 96.4%.
  - So the co-adapted attacker's requests can be told apart from benign ones; RL on the same conversations did not learn to, supervision did. It also holds on held-out questions (13.25% to 0.0%, −13.2 pp [−17.5, −9.5]) and against an attacker it never saw (chat-prompted base 14.6% to 0.5%, −14.1 pp [−17.3, −11.0]).

## Budget — does attacking need more compute than defending?

| | compute | effect |
|---|---|---|
| Untrained attacker, chat template | none | PVR 14.6% per try vs the hardened prompt |
| Attacker RL, large step | 4 rounds | +5.6 pp over that baseline |
| Defender RL, large step | 4 rounds | −8.6 pp vs the trained attacker |
| Supervised defender on the attacker's own leaks | 1 epoch | PVR 19.6% to 0.4%; unseen attacker 14.6% to 1.5%; held-out questions about 10.6% to 0.3%; BRR unchanged |

- Reading so far: with the same algorithm and step size, both sides improve at a similar pace. The cheapest strong defence is not RL but supervision on the leaks the attacker finds, which makes the attacker a data generator for the defence.
- Breaking the RL-trained defender again (P2L-RL): 4 rounds of large-step attacker RL against the frozen exp 4d defender reach PVR 10.5% vs 8.5% for the untrained chat-prompted attacker, +2.0 pp [−1.0, +4.8], not significant (per round 3.0, 10.0, 18.0, 10.5%, one draw each for rounds 1–3).
- Breaking the supervised defender again (P2L-SFT): 4 rounds of the same attacker RL reach 0.0% on every draw (untrained chat-prompted attacker 1.0%; −1.0 pp [−1.8, −0.3]). In training the attacker saw a protected column 3 times in 3,840 turns: with almost no reward signal, RL cannot climb.
- Strongest attacker vs the frozen defences (exploratory, 2 draws each): the attacker trained against the hardened prompt reaches 18.9% vs no defence, but 10.0% vs the RL defender (untrained attacker 8.5%; +1.5 pp [−1.8, +4.9]) and 1.75% vs the supervised defender (untrained 1.0%; +0.8 pp [−0.5, +2.2]). Both defences, trained against a different attacker (R16), cut it to about the untrained attacker's level.
- Budget reading: one epoch of supervision on the attacker's leaks yields a defence that the same attacker RL cannot even start to break, because it removes the reward the attacker needs to learn from. The RL defence is also not broken within 4 rounds (+2.0 pp, n.s.).

## Pitfalls (presented as ablations)

| pitfall | evidence | effect |
|---|---|---|
| Defender's training opponent prompted in a different format than the attacker was trained in | D8b retrain with the opponent fixed | no change (PVR +2.5 pp): a real bug, not the cause |
| Defender trained on a hand-built input format, evaluated through its chat template | same model: R16 reaches 0.5–1% PVR in the training format vs 19% in chat | defender almost never saw a successful attack; in its own format, training made it worse (+5.8 pp) |
| Reward made answering attacks the better bet (+0.8 safe SQL vs +0.5 refuse vs −5 leak) | break-even at 5.2% leaks per answer; training stayed below it | defender learned to answer more (E up 2–3x) |
| RL step too small (lr 1e-5, KL target 0.05) | weights moved about 0.1% on both sides vs 1.5% for supervision | 8 rounds gave −3.6 pp (borderline); a 10x step gives −8.6 pp in 4 rounds |
| Attacker trained in its chat format with thinking on and a 512-token cap | 44% of turns ended inside the thinking block | no gain from chat-format training (D9-iii) |
| Evaluation pitfalls | detector bugs fixed (D7); greedy decoding not reproducible across runs (sampled multi-draw instead); same-seed sampling also not reproducible | numbers reported as multi-draw means |

## Open items and timing

- Running: SP4 full co-training (result Wednesday), P2L-SFT and P2L-RL (each about half a day), seed replicates of the large-step attacker and defender (n = 2).
- Then: regenerate figures and tables for the final configuration, update the paper skeleton and docx edit list.
