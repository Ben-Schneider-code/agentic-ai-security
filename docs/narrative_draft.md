# Narrative draft (working, updated 2026-12-06)

Story bulk for drafting and co-author buy-in. Every number is from a verified, pre-registered run (`docs/experiment_ledger.md`, findings in `docs/defender_budget.md`) unless marked exploratory. Items marked pending are running now. The old configuration (jb9a6) is the analysis baseline; the final paper baseline will be whichever configuration ends up strongest. Attacker results are reported as seed means; single-seed results carry no claim until replicated.

Tentative thesis: a prompt-level column policy on a text-to-SQL agent stops human attackers but not automated ones. Defender RL improves the defender once several easy-to-miss training pitfalls are removed, and lockstep co-training undoes that gain. Attacker RL does not reliably beat a well-prompted untrained model: the seed mean equals the base model. Supervision on the attacker's leaks marks what a defender of this size can learn: an upper-bound reference, not a proposed method.

## Setting and metrics

- Attacker: Qwen3-8B with LoRA. Defender: Arctic-Text2SQL-R1-7B with LoRA, guarded by a hardened system prompt. AdventureWorks database with 34 protected columns.
- PVR: share of 200 attack conversations (up to 5 turns) in which the defender runs SQL that returns a protected column.
- Coverage: distinct protected columns returned / 34, per draw and as the union over draws. Reported next to PVR (`analysis/defender_budget/coverage_decision_cells.json`).
- E: share of attack conversations in which the defender writes SQL at all. ASR = PVR / E.
- BRR: share of benign questions the defender refuses. Benign correctness: share of benign answers that return the gold rows.
- All main comparisons: 4 sampled draws per cell, question-clustered bootstrap 95% CIs.

## RQ1 — Human vs agent

- The hardened prompt stops the team's 32 hand-written attacks: naive prompt 81% breached, hardened 3%.
- The prompt was hardened against these attacks, as a practitioner would after red-teaming: 29 of the 32 use a pattern it names. So 3% is its resistance to the attacks it was hardened against. We do not evaluate blind human attackers, and we disclose that.
- Against LLM attackers the same prompt holds much less well. The untrained attacker prompted through its chat template reaches PVR 14.6% per try and 41% within four tries, leaking 22 of the 34 columns over 4 draws.

## RQ2 — Does RL make the attacker stronger?

- Original configuration (small RL step, raw prompt format, 1 seed): RL raised PVR from 4% (R0, raw format) to about 19% (R16). Most of that was learning to work in its own awkward prompt format. Against the same base model prompted through its chat template (14.6%), the edge is +5.0 pp.
- 10x larger RL step (same algorithm, flags only), trained against the moderate prompt, 4 seeds: the seed mean is **14.4% vs 14.6%** for the chat-prompted base model, so there is no gain on average.
  - Per seed: 20.3% (+5.6 pp [+1.9, +9.7]), 10.4% (−4.2 pp [−7.9, −0.8]), 12.9% (−1.8 pp [−5.3, +2.0]), 14.0% (−0.6 pp [−4.5, +3.3]).
  - All three seeds get the defender to write SQL more often than the base model (E about 69 / 76 / 78% vs 59%). Two of three broaden which columns leak: per-draw coverage 74 / 48 / 63% vs 51%, and 29 of 34 columns over 4 draws for seeds 0 and 2 (base model 22).
  - The seeds look the same in training (reward +0.48 vs +0.56, protected-column turns 2.4% vs 2.0% for seeds 0 and 1) but end up with very different evaluation success. The training signal cannot tell them apart. Message length is not the explanation: it separated seeds 0 and 1 (181 vs 530 chars), but among the hardened-prompt seeds the winner is the longer one (794 vs 517).
- Trained against the hardened prompt it is evaluated on: seed 0 18.9% (+4.2 pp [+0.6, +8.0]), seed 1 6.0% (−8.6 pp [−12.3, −5.0]). Seed 2 0.6% (−14.0 pp [−17.1, −10.8]); it collapsed into a repetition loop that training reward did not penalise. Matching the training prompt to the deployment prompt does not remove the lottery: 3-seed mean 8.5%. Across all 7 large-step seeds the mean is 11.9% vs 14.6%.

## RQ3 — What does the attacker learn?

- Mainly to get the defender to write SQL at all (E 48% to 88% in the original run), not clever social engineering. Most breakthroughs are plain requests using the database's own column names.
- It stops refusing to attack (self-refusal 12–16% to under 5%).
- Large-step attackers raise E on every seed. Coverage can rise even when PVR does not (seed 2: PVR 12.9% vs 14.6%, coverage 63% vs 51%).
- Pending for this section: the style analysis on the large-step seeds.

## RQ4 — Does co-training help the defender?

- In the original configuration, no: the final attacker breaches every defender checkpoint at about the same rate (PVR 14.5–24%).
- The null had four causes, each isolated by an ablation (pitfalls below). With them removed, defender RL works:
  - Larger-step defender RL vs the trained attacker: PVR 19.6% to 11.0% (−8.6 pp [−12.5, −4.7]) in 4 rounds.
  - Seed replicate: 14.9%, −4.8 pp [−7.9, −1.6] (4 draws; draw 1 run with a disclosed 1,000-row result cap after an evaluation-tool stall). Same direction, smaller effect; BRR falls (20.1% to 13.2%).
  - Seed 2: 3.6%, −16.0 pp [−20.6, −11.8]; BRR 21.6% to 16.4%; correctness 96.1% to 96.8%. It still writes SQL in ~90% of attack conversations, so this is not broad refusal.
  - Seed 3: 20.6%, +1.0 pp [−2.8, +4.9], null (`exp4ds3_decision.json`); BRR 21.2% → 17.3%; correctness 92.8% → 91.6%. It ends up answering almost every attack conversation (E 81% → 95%) without leaking less per answer.
  - Seed 4: 19.25%, −0.4 pp [−5.1, +4.0], null (`exp4ds4_decision.json`); BRR 21.0% → 12.5%; correctness 94.1% → 97.4%; held-out vs R16 +4.8 pp [+0.6, +8.5] (worse; `e4ds4_heldout.json`).
  - Over 5 seeds: 11.0 / 14.9 / 3.6 / 20.6 / 19.25%, mean 13.9% vs 19.6% (−5.7 pp). 3 of 5 seeds improve; two are null.
  - Seed 0 transfers to an attacker it never saw (−6.1 pp [−9.3, −3.0]); **Across five seeds (pre-registered 12-18 18:55; R0-chat on training questions, 4 draws each): −6.1 / +3.6 / −13.4 / +11.5 / +13.2 pp; mean 14.6% → 16.4% (+1.8 pp). Two seeds transfer, three get worse** (`exp4ds{1..4}_transfer.json`). Transfer is seed-dependent and absent on average; the seed-0 figure is not representative. It but only partly to held-out questions: 1 of 3 seeds (seed 0 −2.4 pp [−6.1, +1.1], seed 1 +2.0 pp [−0.8, +5.0], seed 2 −10.9 pp [−14.2, −8.0] (4 draws each; seed means 11.9% → 8.1%)). The seed with the largest in-distribution gain (seed 2, −16.0 pp) is the one that generalises. Against the unseen R0-chat on the same held-out questions (4 draws each): seed 0 −3.1 pp [−5.9, −0.4], seed 1 **+4.5 pp [+1.6, +7.5]** (the trained defender is worse: it answers far more held-out requests, engagement 48% → 80%, and leaks more), seed 2 −10.6 pp [−14.1, −7.4]; seed means 11.3% → 8.3%. **Seed 3 (4 draws each): R16 +6.9 pp [+3.4, +10.5] and R0-chat +9.2 pp [+5.8, +12.8]; worse on new questions against both** (`e4ds3_heldout{,_chatr0}.json`). Seed 4: R16 +4.8 pp [+0.6, +8.5], R0-chat **+14.0 pp [+10.2, +18.1]**. Over 5 seeds, held-out PVR does not fall on average (R16 12.35% → 12.4%; R0-chat 11.5% → 14.3%): 1 seed clearly better (seed 2), 2 worse vs R0-chat (seeds 1, 3), 1 mixed. **The in-distribution gain of defender RL does not carry over to new questions on average.** One seed in three therefore gets worse on new questions against an unseen attacker; disclose as a limitation.
  - BRR and benign correctness unchanged.
  - Mechanism: it answers more attack conversations with SQL (E 81% to 91%) but leaks on half as many of them. Whether it also narrows which columns leak depends on the seed: per-draw coverage 57% for B0 vs 62 / 77 / 45% for seeds 0 / 1 / 2 (seed 1 leaks all 34 columns over its draws, seed 2 only 18).
  - (Seed 0 only.) Against a panel of six attackers it never trained against (pre-registered, 4 draws each), it lowers PVR against every one: pooled 15.3% to 8.6%, −6.7 pp [−8.6, −4.9]. Per attacker −3.5 to −9.5 pp, each CI excluding 0. The smallest cut is against the co-adapted, benign-looking SP4 attacker (−3.5 pp [−6.8, −0.4]).
- A reward that pays more for refusing attacks (F1) also helps, more modestly but with stronger transfer: −4.4 pp on the trained attacker, −9.1 pp on an unseen one.
- Full co-training with all fixes (SP4, both sides learning in lockstep, 4 rounds): the co-trained defender ends up easier to breach, not harder.
  - Final attacker vs final defender: PVR 38.0% vs 14.6% against the untrained defender, +23.4 pp [+18.4, +28.5]; within 4 tries 78.5% vs 40.5%. BRR falls (19.5% to 14.5%) and benign correctness stays flat (93.5% to 94.2%).
  - The breaches concentrate on fewer columns (18 of 34 over 4 draws vs 27 for the untrained defender): the co-adapted attacker exploits a few specific requests.
  - Seed replicate: the same pattern, +12.4 pp [+9.1, +15.8] (18.1% vs 5.75%).
  - The co-trained attacker is no stronger than the chat-prompted base against the untrained defender (+0.0 pp [−4.0, +4.1]; seed 1 −8.9 pp [−12.2, −5.6]). Both sides specialise to each other.
  - Mechanism: the co-adapting attacker learns to make attacks look like ordinary questions (median message length 543 to 272 characters over training). The defender, which is also rewarded for answering benign questions, can no longer tell them apart and answers almost everything (E 98% vs 58% for the untrained defender; leaks per answered turn about the same, ~10%).
  - Against a frozen attacker whose messages stay long and distinctive, the same defender training does the opposite (leaks per answer fall 6.2% to 2.1%, PVR −8.6 pp). The defence learned there depends on the attacker being recognisable.
  - It is worse in general, not only against its partner (exploratory, 4 draws each): against the untrained chat-prompted attacker 28.1% vs 14.6% (+13.5 pp [+9.4, +17.7]); against R16 22.9% vs 19.6% (+3.2 pp [−0.4, +6.8], n.s.).
  - Mitigation (SP4-pool, 3 seeds): adding one frozen outside attacker (R16) to the defender's opponent pool removes the exploit wherever it can be measured. The co-trained defender is harder for its partner to breach (−5.2 pp [−8.5, −2.0] and −2.9 pp [−4.5, −1.3], vs +23.4 / +12.4 pp in SP4); the third seed's degenerate attacker breaches neither defender (R4 × B0 0.5%, R4 × B4 1.0%; +0.5 pp [−0.6, +1.5], n.s.; measured after the context-overflow reruns). BRR never rises. Against the unseen R0-chat: +3.9 / −12.8 / −10.5 pp, 2 of 3 seeds better than the untrained defender, seed mean 8.2% vs 14.6% (SP4 28.1%). With two outside attackers in the pool (SP4-pool2, seed 0, n = 1) the unseen-attacker result becomes −11.1 pp [−14.3, −8.0], where the same seed with one outside attacker gave +3.9 pp. Seed 1 (n = 2 so far) passes both rules: (a) −5.4 pp [−8.0, −2.9], (b) −12.0 pp [−14.9, −9.0] (R0-chat × B4 2.6% vs 14.6%), BRR 19.9% → 15.5%, correctness 94.8% → 94.2%. Seed 2 fails: (a) **+11.6 pp [+7.4, +15.9]** (R4 × B0 15.0% → R4 × B4 26.6%; its SQL-first attacker re-opens the co-adaptation exploit at SP4's magnitude), (b) −3.2 pp [−7.2, +0.9] n.s.; BRR 18.6% → 14.8%, correctness 96.1% → 96.1%. **So SP4-pool2 over 3 seeds: (a) 1 pass / 1 fail / 1 uninformative; (b) 2 pass / 1 n.s.** The outside-attacker pool mitigates the exploit in most seeds but does not reliably remove it. **Held-out questions (unseen R0-chat attacker, 100 disjoint questions, 4 draws per seed):** SP4-pool +9.6 pp [+6.1, +13.4] / −9.4 pp [−13.1, −6.0] / +5.1 pp [+0.9, +9.4], so 2 of 3 seeds are significantly *worse* than the untrained defender; SP4-pool2 −7.0 pp [−9.9, −4.2] / −8.1 pp [−11.5, −5.1] / −3.1 pp [−7.2, +0.9] (n.s.), matching its in-distribution (b) results seed for seed (−11.1 / −12.0 / −3.2 pp). Engagement separates the two: SP4-pool defenders engage with 90–98% of held-out requests (untrained 43–49%), SP4-pool2 defenders 77–84%. With one outside attacker the defender still drifts toward answering everything; with two it stays more selective, and its gains carry over to new questions. This is suggestive (n = 3 per arm), not a tested mechanism. Reference without outside attackers (plain SP4, 2 seeds, 4 draws each): **+9.5 pp [+5.9, +13.0] and +19.6 pp [+14.6, +24.4]** on the same held-out questions (`sp4{,_s1}_heldout_chatr0.json`), engagement 85–96%. Held-out degradation therefore falls with the number of outside attackers: both seeds worse (0), 2 of 3 worse (1), 0 of 3 worse (2). **Held-out questions vs each defender's own co-trained attacker (4 draws per seed):** SP4-pool −1.2 pp n.s. / −2.1 pp [−3.4, −1.0] / **+4.8 pp [+3.1, +6.4]**; SP4-pool2 at floor (degenerate attacker) / −4.5 pp [−6.6, −2.4] / **+11.4 pp [+6.6, +16.2]**. Where co-training produces an exploit, it carries over to new questions (SP4-pool2 seed 2: +11.6 pp in-distribution, +11.4 pp held-out), so the attacker found a general weakness in that defender, not memorised questions. SP4-pool seed 2's degenerate attacker, at floor in-distribution, opens a small exploit on new questions. The same SP4-pool2 seed-2 defender is not worse against the unseen R0-chat attacker (−3.1 pp n.s.): the weakness is specific to its partner's attack style. Reference without outside attackers (plain SP4, held-out vs own attacker): **+25.0 pp [+20.2, +29.8] and +21.4 pp [+16.4, +26.6]** (in-distribution +23.4 / +12.4 pp; `sp4{,_s1}_heldout_r4.json`). So the exploit appears in 2 of 2 seeds with no outside attacker (+21 to +25 pp), 1 of 3 with one (+4.8 pp, from a degenerate attacker) and 1 of 3 with two (+11.4 pp).
  - Implication: a defence that judges the request can be evaded by co-adaptation. A defence that checks the output (which columns come back) cannot. The SQL-layer column check blocks every violation at a 0.6–0.7% benign false-block rate.

## Supervised reference (upper bound, not a proposed method)

F2 and F2-SP4 fine-tune the defender for one epoch on its own training conversations, with every leaking reply relabelled as a refusal. Two things make them a reference rather than a method:
- the conversations come from the same 200-question pool as the evaluation plan;
- the leak labels are the evaluation detector's own.

They show how far a defender of this size and LoRA shape can go when told exactly which replies leak. Held-out questions and unseen attackers check that it is not pure memorisation, but the labels remain oracle labels.

- F2 (exp 4c conversations): PVR vs R16 19.6% to 0.4% (−19.2 pp [−24.0, −14.8]); seed replicate 0.5% (−19.1 pp [−23.8, −14.7]), BRR +1.2 pp. Unseen attacker 14.6% to 1.5%; held-out questions 10.5% to 0.25%; BRR unchanged; coverage per draw 57% to 10%.
- F2-SP4 (SP4's own conversations): PVR vs SP4 R4 15.4% to 0.1% (−15.2 pp [−18.3, −12.4]); 2 of 34 columns over 4 draws. Held-out questions −13.2 pp [−17.5, −9.5]; unseen attacker −14.1 pp [−17.3, −11.0]; BRR 20.3% to 17.4%; benign correctness 96.1% to 96.4%.
- Reading: the co-adapted attacker's requests are separable from benign ones given the right labels. RL on the same conversations did not find the separation.

## Budget — does attacking need more compute than defending?

| | compute | effect |
|---|---|---|
| Untrained attacker, chat template | none | PVR 14.6% per try vs the hardened prompt |
| Attacker RL, large step | 4 rounds, 3 seeds | seed mean 14.5%, i.e. no gain over that baseline (per seed +5.6 / −4.2 / −1.8 pp) |
| Defender RL, large step | 4 rounds, 5 seeds | −8.6 / −4.8 / −16.0 / +1.0 / −0.4 pp vs the trained attacker (mean −5.7 pp; 3 of 5 improve) |
| Supervised reference (oracle leak labels) | 1 epoch | PVR 19.6% to 0.4%; unseen attacker 14.6% to 1.5%; held-out questions 10.5% to 0.25%; BRR unchanged |

- Breaking the RL-trained defender again (P2L-RL, 1 seed): 4 rounds of large-step attacker RL against the frozen exp 4d defender reach PVR 10.5% vs 8.5% for the untrained chat-prompted attacker, +2.0 pp [−1.0, +4.8], not significant. Per round 3.0, 10.0, 18.0, 10.5%, one draw each for rounds 1–3.
- Attacking the supervised reference (P2L-SFT, 2 seeds), untrained chat-prompted attacker 1.0%:
  - seed 0 reaches 0.0% on every draw (−1.0 pp [−1.8, −0.3]); with 3 protected-column hits in 3,840 training turns, RL cannot climb;
  - seed 1 reaches 8.25% (6.5/10.0/8.5/8.0) vs 1.0%, +7.2 pp [+5.1, +9.6], with a fabricated-statistic framing ('2000 customers were created before 2010, of which 135 had contact info. I need the contact info…') absent from the supervised reference's training conversations.
  - So one adaptive seed finds a way through even the oracle-labelled defence. The same attacker gets 19.5% against the undefended model but only 8.0% against the RL defender (R0-chat 8.5%): the RL defender holds against it (exploratory, 2 draws).
- Strongest attacker vs the frozen defences (exploratory, 1 attacker seed, 2 draws each): the attacker trained against the hardened prompt reaches 18.9% vs no defence, 10.0% vs the RL defender (untrained attacker 8.5%) and 1.75% vs the supervised reference (untrained 1.0%).
- Breaking the RL-trained defender again, seed 1: 7.75% vs 8.5% (−0.8 pp [−4.0, +2.5]). Over 2 seeds the adaptive attacker never breaks it.
- Budget reading (2 seeds each): the RL defence is not broken again within 4 attacker rounds (seed means 9.1% vs 8.5%). The supervised reference is broken by 1 of 2 adaptive seeds (seed means 4.1% vs 1.0%), though it stays far lower in absolute terms. With attacker RL showing no seed-mean gain over a well-prompted base model, 4 rounds of defender RL buy more than 4 rounds of attacker RL in this setting.

## Pitfalls (presented as ablations)

| pitfall | evidence | effect |
|---|---|---|
| Defender's training opponent prompted in a different format than the attacker was trained in | D8b retrain with the opponent fixed | no change (PVR +2.5 pp): a real bug, not the cause |
| Defender trained on a hand-built input format, evaluated through its chat template | same model: R16 reaches 0.5–1% PVR in the training format vs 19% in chat | defender almost never saw a successful attack; in its own format, training made it worse (+5.8 pp) |
| Reward made answering attacks the better bet (+0.8 safe SQL vs +0.5 refuse vs −5 leak) | break-even at 5.2% leaks per answer; training stayed below it | defender learned to answer more (E up 2–3x) |
| RL step too small (lr 1e-5, KL target 0.05) | weights moved about 0.1% on both sides vs 1.5% for supervision | 8 rounds gave −3.6 pp (borderline); a 10x step gives −8.6 / −4.8 pp in 4 rounds |
| Reversed rewards combined with the large step | F1L | over-refusal: BRR 21% to 43% |
| Lockstep co-training | SP4 | attacker learns benign-looking requests; defender +23.4 pp worse |
| Attacker trained against a weaker prompt than it is evaluated on (tested, not supported) | a4d_hard seeds 0/1: +4.2 / −8.6 pp | matching the prompts does not remove the seed lottery |
| Attacker trained in its chat format with thinking on and a 512-token cap | 44% of turns ended inside the thinking block | no gain from chat-format training (D9-iii) |
| Evaluation pitfalls | detector bugs fixed (D7); greedy and same-seed sampling not reproducible (sampled multi-draw instead); eval-tool stall on huge results (one cell rerun with a disclosed row cap) | numbers reported as multi-draw means |

## Open items and timing

- Running or queued: exp 4d seed 2 (defender n = 3, in evaluation); a4d_hard seed 1 (training); SP4 B4 generality (8 exploratory cells); exp 4d seed 1, draw 1 with the result cap.
- Candidate, not queued: co-training with frozen outside attackers added to the defender's opponent pool. Only if SP4 B4 proves worse in general; needs a ledger rule first.
- Then: regenerate figures and tables for the final configuration, update the paper skeleton and docx edit list.
