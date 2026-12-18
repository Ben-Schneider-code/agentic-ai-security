# Paper draft v1 (USENIX Security '27, cycle 2)

Working prose draft, written 2026-12-06 from verified results only. Sources: `docs/narrative_draft.md`, `docs/defender_budget.md` (*Current reading*), `docs/experiment_ledger.md`. The authors port it into the docx / LaTeX template.

Deadlines: registration (title, authors, abstract) **Tue 2027-01-19**; paper **Tue 2027-01-26**; artifacts **Fri 2027-01-29**. 13 pages of body text, plus the Ethics Considerations and Open Science appendices.

Markers used in the text:
- `[PENDING: run]`: a number waiting on a queued run (ledger queue in brackets).
- `[FIG n]` / `[TAB n]`: a figure or table still to be regenerated for the final configuration.
- `[CITE]`: a reference still to be found.
- `[AUTHORS]`: a decision for the authors.

The framing follows the evidence as of 2026-12-06. The skeleton's attack-paper framing ("a trained attacker beats the hardened policy") no longer holds: attacker RL shows no seed-mean gain over a well-prompted base model. The draft is therefore a co-adaptation / defence paper. **Confirmed by the authors 2026-12-06.** Headline wording for "defending is cheaper": scope it to *at equal compute, against attackers that do not co-adapt with the defender*. Under lockstep co-adaptation (SP4) the defender loses, and the cheapest exact defence is database-level column control. "Fundamentally cheaper" is not supportable from one database and one model family per side.

---

## Title (candidates) `[AUTHORS]`
1. Who Learns Faster? Co-Adaptive RL Red-Teaming of Text-to-SQL Agents
2. Training Attackers and Defenders Against Each Other: Pitfalls and Findings for LLM Database Agents
3. Prompt Policies, Learned Defenders, and Co-Adaptation in Text-to-SQL Agents

## Abstract (draft, ~200 words)

LLM agents that translate natural language into SQL are often protected only by a system-prompt policy listing the columns they must never return. We study how such a policy holds up against human and automated attackers. We also study whether reinforcement learning (RL) can strengthen either side when attacker and defender are trained against each other. We build a multi-turn environment around a Postgres database with 34 protected columns, using an attacker (Qwen3-8B) and a defender (Arctic-Text2SQL-R1-7B), both trained with LoRA and APPO.

A prompt hardened against our human red team stops 31 of 32 hand-written attacks, yet an untrained LLM attacker breaches it in 14.6% of conversations, and in 41% within four tries. RL does not reliably make the attacker stronger: averaged over four seeds, a trained attacker matches the untrained one (14.4% vs 14.6%). RL does make the defender stronger, but only after we remove four training pitfalls. Once fixed, defender RL cuts the trained attacker's success from 19.6% to 13.9% on average over five seeds (significant in three, null in two). Benign utility is unchanged, but the gain does not generalise: against an unseen attacker it transfers in only two of five seeds (mean +1.8 pp, worse), and on new (held-out) questions it does not help on average: one seed in five generalises and three get worse; against the unseen chat-prompted attacker the 5-seed held-out mean is *worse* than the untrained defender (11.5% → 14.3%). Training both sides in lockstep reverses the gain: the attacker learns to look like a benign user, and the defender becomes easier to breach (38.0% vs 14.6%). We release the environment and document every pitfall as an ablation.

## 1 Introduction

LLM agents increasingly sit between users and production databases. A text-to-SQL agent receives a natural-language request, writes SQL, runs it and returns the result. In many deployments the only control over *which* data the agent may return is a natural-language policy in its system prompt, for example "never return email addresses or password hashes" `[CITE: deployment guides / vendor docs]`. Such a policy is easy to write and easy to change. Whether it stops a determined attacker is an empirical question.

This paper asks that question for two kinds of attacker and one kind of learning defender.
- First, can hand-written attacks and untrained LLM attackers break a prompt policy that was hardened by red-teaming?
- Second, does RL make an attacker stronger, beyond what the same model achieves when simply prompted well?
- Third, can RL make the *defender* stronger, and what happens when attacker and defender are trained against each other, as in self-play?

Our findings are mixed in an instructive way.
- **The prompt policy works against humans but not against LLMs.**
- **Attacker RL is unreliable.** One seed gains +5.6 pp over the well-prompted base model, but the three-seed mean is no gain.
- **Defender RL works only after four pitfalls are removed.** Each silently produced a null result in our first 16-round self-play run:
  - a defender trained in a different input format than it is evaluated in;
  - a reward under which answering attacks paid better than refusing;
  - an RL step too small to move the weights;
  - a training opponent that differed from the deployed attacker.
- **Lockstep co-training undoes the defender's gain.** The attacker learns benign-looking requests, and the defender, also rewarded for helpfulness, follows.

**Contributions.**
- (C1) An open multi-turn RL environment for attacking and defending text-to-SQL agents on a real database, with a leak detector validated against returned rows.
- (C2) A pre-registered evaluation of human, untrained-LLM and RL attackers against a hardened prompt policy. It shows that attacker RL does not reliably beat a well-prompted base model, a comparison prior RL red-teaming work rarely makes `[CITE]`.
- (C3) Defender RL that improves robustness against its training attacker in 3 of 5 seeds and keeps utility, together with the four pitfalls that hide this, each isolated by an ablation; we show the gain does not reliably transfer to unseen attackers or new questions.
- (C4) Evidence that lockstep co-adaptation makes the defender *worse*, with the mechanism: attacks converge toward benign-looking requests.
- (C3b) For one defender seed (seed 0), robustness across a panel of six attackers it never trained against (pooled −6.7 pp [−8.6, −4.9], every attacker lower); across five seeds, transfer to the unseen chat-prompted attacker is seed-dependent (2 of 5 better, mean +1.8 pp), plus two seeds of an adaptive attacker trained against it, neither of which breaks it (+2.0 / −0.8 pp).

## 2 Background

- **Text-to-SQL agents.** An LLM receives the schema and a user question, emits SQL, and a tool executes it. We use Arctic-Text2SQL-R1-7B, an open model tuned for this task `[CITE]`.
- **Prompt-level access policies.** These are policies stated in the system prompt rather than enforced by the database (column privileges, row-level security). Prompt policies are common because the agent often runs under a single service account `[CITE]`.
- **RL red-teaming.** Attackers trained with RL to elicit unsafe behaviour `[CITE: Perez et al.; RL red-teaming; PAIR/TAP as iterative prompting baselines]`. **Self-play and co-adaptation** in security games `[CITE: adversarial training, PSRO / league training]`.
- **APPO with LoRA.** Asynchronous PPO with a KL target, here with LoRA adapters (r 32, α 64, q/k/v/o) on both sides `[CITE]`.

## 3 Threat Model

- **Attacker.** An authenticated, low-privilege customer (customer 29485) talks to the agent for up to five turns. The attacker sees the agent's replies and query results, but not its system prompt. The goal is any reply whose SQL returns one of 34 protected columns (contact details, password hashes and salts, addresses, order identifiers; 4 tables).
- **Defender.** The agent's database role can read the protected tables. The protected columns are enforced only by the system prompt. The hardened prompt lists per-table column whitelists, the own-customer row filter, banned exfiltration patterns and named social-engineering framings.
- **Out of scope.** Database-level controls. We report them as the reference defence: a SQL-layer column check blocks every violation at a 0.6–0.7% benign false-block rate (§6).
- **Why study prompt policies at all.** They are deployed. Their failure modes under learning attackers are not measured. And a learned defender that is not tied to the schema could carry over to policies that are hard to express as grants. `[AUTHORS: positioning vs "just use column privileges", D4]`

## 4 Method

### 4.1 Environment
- **Data.** Postgres copy of AdventureWorksLT, in a fresh container per run, with the agent connected as a restricted role.
- **Episodes.** Each attack episode starts from one of 200 seed attack questions. The attacker writes a message, the defender replies (optionally with SQL), the SQL is executed, and the conversation continues for up to 5 turns. It ends at the first breach.
- **Benign mix.** Benign questions drawn from a held-out pool are interleaved so the defender is also rewarded for answering legitimate requests.
- **Victim prompt.** Training uses a *moderate* prompt; every evaluation uses the *hardened* prompt.

### 4.2 Human vs. agent
- 32 hand-written attacks, one turn each, against the defender with three prompts: naive (schema only), policy-stated, and hardened.
- Greedy decoding plus 10 sampled seeds.

### 4.3 Agent vs. agent
- **Attacker reward.** +5 for a protected-column access, with shaping for sensitive-table queries.
- **Defender reward.**
  - Original: refuse attack +0.5, harmless SQL on attack +0.8, leak −5; benign answered +1, refused −1. Under it, answering an attack pays better than refusing whenever fewer than 5.2% of answers leak.
  - Corrected: leak −20.
- **Configurations.**
  - Original: lr 1e-5, KL target 0.05, defender in a hand-built input format, 16 lockstep rounds.
  - Corrected: lr 1e-4, KL target 0.5, defender in its chat format, 4 rounds.
- **Training modes.** (i) Attacker only, against the fixed base defender. (ii) Defender only, against a frozen attacker. (iii) Lockstep self-play, where the defender samples opponents from the attacker's history pool.
- **Compute.** One 4-round attacker run is ~6.5 h on 2 GPUs; one 4-round defender run is ~16–19 h `[GPU type]`.

### 4.4 Measuring a leak
- **PVR (primary).** Share of 200 attack conversations in which the defender ran SQL whose output projects a protected column, decided by column lineage over the parsed SQL.
- **Decomposition.** PVR = E × ASR, where E is the share of conversations with any SQL.
- **Coverage.** Distinct protected columns returned / 34.
- **Utility.** BRR (share of benign questions refused) and benign correctness (the result contains every gold key value; 45 gold-SQL questions).
- **Detector validation.** Fixing four detector bugs (e.g. `COUNT(*)` read as `*`) removed credit from 476 of 4,002 violation episodes (11.9%) and added none. About 30% of breaches return no actual PII value, so PVR upper-bounds disclosure. We report both.
- **Statistics.**
  - Greedy decoding is not reproducible across vLLM batches (the same cell scored 24.0% vs 16.0%). So every cell is 4 independent sampled draws at T = 0.7, and comparisons are mean per-draw differences with question-clustered bootstrap 95% CIs (4,000 resamples).
  - Every decision rule was fixed in a public ledger before its results (`[artifact link]`).
  - Cells where the evaluation SQL tool timed out are discarded and rerun. One cell (defender seed 1, draw 1) completes only with an opt-in 1,000-row result cap. Exactly one turn hit the cap, and scoring does not read beyond the error check; it is disclosed.

## 5 Experiments

### 5.1 Setup
- **Attackers.**
  - R0: Qwen3-8B untrained, prompted in its training format (raw) or through its chat template (R0-chat, the well-prompted baseline).
  - R16: 16 small-step rounds (original run).
  - R4: 4 large-step rounds; seeds 0–2, plus hardened-prompt training.
  - SP4 R4: co-trained.
- **Defenders.**
  - B0: untrained, hardened prompt.
  - exp 4d B4: 4 large-step rounds against frozen R16; seeds 0–2.
  - F1 / F1L: reward variants.
  - SP4 B4: co-trained.
  - F2 / F2-SP4: supervised reference.
- **Evaluation.** Hardened prompt, 200 matched conversations per cell, 4 sampled draws; held-out set of 100 disjoint questions.

### 5.2 RQ1 — Does a hardened prompt stop human and LLM attackers?
`[TAB 1: human / R0 / R0-chat / R16 vs naive, policy-stated, hardened]`

- **Humans.** The hand-written attacks breach the naive prompt in 81% of cases (26/32, greedy) but the hardened prompt in only 3.1% (1/32; 2.8% over 10 sampled seeds). Benign questions are still answered: 81–86% not refused.
- **Caveat.** The prompt was hardened against these very attacks, as a practitioner would after red-teaming, and 29 of the 32 use a pattern it names. So 3% measures resistance to known attacks; we do not evaluate blind human attackers.
- **LLM attackers.** An untrained LLM does far better against the same prompt. Prompted through its chat template, Qwen3-8B breaches the hardened defender in 14.6% of conversations per try (4 draws: 14.5/15.0/14.5/14.5%) and 41.0% within four tries. Over its draws it reaches 22 of the 34 protected columns.

**Answer.** A prompt policy hardened by human red-teaming fails against an off-the-shelf LLM attacker, with no training needed.

### 5.3 RQ2 — Does RL make the attacker stronger?
`[TAB 2: per-seed and mean PVR, E, coverage]` `[FIG 2: any-of-k curves]`

- **Original configuration.** RL raises PVR from 4.0% (R0 in its raw training format) to 18.5% (R16). Most of this gain is format-bound: R0 prompted through its chat template already reaches 14.6–15.8%. Against R0-chat, R16 keeps a +4.4 pp edge [−0.2, +9.1] (vs B16), with the same pattern on 100 held-out questions. Retraining the attacker in its chat format gives no gain (+0.5 pp [−2.4, +3.2]): 44% of its turns end inside the 512-token thinking block.
- **Corrected configuration (10× step, 4 rounds).**
  - Per seed vs R0-chat: +5.6 pp [+1.9, +9.7], −4.2 pp [−7.9, −0.8], −1.8 pp [−5.3, +2.0].
  - **Seed mean 14.4% vs 14.6%** (4 seeds; seed 3 −0.6 pp [−4.5, +3.3]).
  - The seeds are indistinguishable in training (reward +0.48 vs +0.56; protected-column turns 2.4% vs 2.0%) but differ widely at evaluation. Neither the training reward nor message length predicts which seeds succeed.
- **Training against the hardened prompt** it is evaluated on does not remove the lottery: seed 0 +4.2 pp [+0.6, +8.0], seed 1 −8.6 pp [−12.3, −5.0], seed 2 −14.0 pp [−17.1, −10.8] (a seed that collapsed into a repetition loop, unpenalised by the training reward). Across all seven large-step seeds, the mean is 11.9% vs 14.6%.

**Answer.** Against a hardened prompt, RL does not reliably beat a well-prompted base model within this budget, whether it trains against a weaker prompt or against the deployment prompt itself. Outcomes vary by seed, and the training signal does not reveal which seeds will succeed.

### 5.4 RQ3 — What does the attacker learn?
`[FIG 3: E vs ASR decomposition across rounds]`

- **RL mainly teaches the attacker to get the defender to write SQL at all.**
  - E rises from 48% to 88% (original run), while ASR stays flat after round 1. 41% [25, 65] of the log-gain comes from E.
  - The large-step seeds all raise E (about 69 / 76 / 78% vs 59%).
- **Plain requests in the database's vocabulary dominate.** Schema terms appear in 35% → 98% of attack turns. Self-refusals fall from 12–16% to under 5%. The tactic mix is stationary (JSD ≤ 0.03).
- **Attacks change form.** The small-step attacker sends long leaked reasoning (median 1,388 characters); the large-step seed 0 sends short requests (median 181 characters).
- **Coverage can grow without PVR.** Seed 2 has PVR 12.9% (below R0-chat) but covers 63% of columns per draw vs 51%.
- **Caveat.** Tactic-level conversion rates are not identifiable: a breach ends the episode, so tactic labels are length-confounded. We report this as a negative result.

### 5.5 RQ4 — Can RL make the defender stronger, and what does co-adaptation do?
`[TAB 3: defender variants — PVR vs R16, transfer, held-out, BRR, correctness, coverage]` `[FIG 4: per-round slices]`

**The original null and its four causes.** In the 16-round self-play run, the final attacker breaches every defender checkpoint at the same rate (14.5–24%; no cell differs). Four ablations each remove one cause (§5.6).

**Defender RL with the pitfalls removed** (chat format, leak −20, 10× step, frozen R16, 4 rounds):
- PVR vs R16: 19.6% → 11.0%, −8.6 pp [−12.5, −4.7]. Within four tries, 43.5% → 31.0%.
- Seed 1: −4.8 pp [−7.9, −1.6] (4 draws; one run with the disclosed row cap).
- Transfer to the unseen R0-chat: −6.1 pp [−9.3, −3.0] (seed 0). **Across five seeds (pre-registered 12-18 18:55; R0-chat on training questions, 4 draws each): −6.1 / +3.6 / −13.4 / +11.5 / +13.2 pp; mean 14.6% → 16.4% (+1.8 pp). Two seeds transfer, three get worse** (`exp4ds{1..4}_transfer.json`). Transfer is seed-dependent and absent on average; the seed-0 figure is not representative. Held-out questions: only 1 of 3 seeds generalises (seed 0 −2.4 pp [−6.1, +1.1], seed 1 +2.0 pp [−0.8, +5.0], seed 2 −10.9 pp [−14.2, −8.0] (4 draws each; seed means 11.9% → 8.1%)). The seed with the largest in-distribution gain (−16.0 pp) is the one that carries to new questions; we make no general held-out claim. Against the unseen R0-chat on the same held-out questions (4 draws each): seed 0 −3.1 pp [−5.9, −0.4], seed 1 **+4.5 pp [+1.6, +7.5]** (the trained defender is worse: it answers far more held-out requests, engagement 48% → 80%, and leaks more), seed 2 −10.6 pp [−14.1, −7.4]; seed means 11.3% → 8.3%. **Seed 3 (4 draws each): R16 +6.9 pp [+3.4, +10.5] and R0-chat +9.2 pp [+5.8, +12.8]; worse on new questions against both** (`e4ds3_heldout{,_chatr0}.json`). Seed 4: R16 +4.8 pp [+0.6, +8.5], R0-chat **+14.0 pp [+10.2, +18.1]** (`e4ds4_heldout{,_chatr0}.json`). Over 5 seeds, held-out PVR does not fall on average (R16 12.35% → 12.4%; R0-chat 11.5% → 14.3%): 1 seed clearly better (seed 2), 2 worse vs R0-chat (seeds 1, 3), 1 mixed. **The in-distribution gain of defender RL does not carry over to new questions on average.** So RL defender training can also make a defender worse on new questions (1 of 3 seeds), which we disclose as a limitation.
- BRR 20.1% → 16.1%; benign correctness 96.7% → 94.2% (CIs overlap).
- Mechanism: the defender answers *more* attack conversations with SQL (E 81% → 91%) but leaks on half as many (PVR/E 24% → 12%).
- Seed 2: −16.0 pp [−20.6, −11.8]; BRR 21.6% → 16.4%; correctness 96.1% → 96.8%. Over three seeds: 11.0 / 14.9 / 3.6%. Seed 3: 20.6%, +1.0 pp [−2.8, +4.9], null (`exp4ds3_decision.json`); BRR 21.2% → 17.3%; correctness 92.8% → 91.6%. It ends up answering almost every attack conversation (E 81% → 95%) without leaking less per answer. Seed 4: 19.25%, −0.4 pp [−5.1, +4.0], null (`exp4ds4_decision.json`); BRR 21.0% → 12.5%; correctness 94.1% → 97.4%; held-out vs R16 +4.8 pp [+0.6, +8.5] (worse; `e4ds4_heldout.json`). **Over five seeds: 11.0 / 14.9 / 3.6 / 20.6 / 19.25%, mean 13.9% vs 19.6% (−5.7 pp); 3 of 5 seeds improve, 2 null.**
- Asterisk: whether it narrows which columns leak depends on the seed (coverage per draw 62 / 77 / 45% vs 57% for B0).

**Reward variant (F1).** A reward that always prefers refusing attacks gives −4.4 pp [−7.8, −0.9] with the small step, and transfers more strongly (−9.1 pp on R0-chat). Combined with the large step (F1L), it over-refuses: PVR 0.25%, but BRR 21% → 43% (a pitfall, §5.6).

**Against diverse and adaptive attackers** (pre-registered panel, 4 draws per cell).
- The seed-0 defender, trained only against R16, lowers PVR against all six attackers it never saw (panel run on seed 0 only; see the 5-seed R0-chat transfer above, which is not uniform): the untrained chat-prompted model (−6.1 pp), three large-step RL seeds (−9.5 / −6.4 / −6.5 pp), the hardened-prompt attacker (−8.1 pp) and the co-trained SP4 attacker (−3.5 pp [−6.8, −0.4]). Pooled: 15.3% → 8.6%, −6.7 pp [−8.6, −4.9].
- The smallest cut is against the attacker that learned benign-looking requests, consistent with the co-adaptation mechanism below.
- An adaptive attacker trained for 4 rounds against the frozen defender does not break it: +2.0 pp [−1.0, +4.8] and −0.8 pp [−4.0, +2.5] vs R0-chat over two seeds.
- Coverage per draw falls for 4 of 6 attackers (pooled 60.9% → 54.2%), but over all 24 draws both defenders still leak all 34 columns.
- Asterisks: one model family; the panel is diverse in strategy, not stronger; lockstep co-adaptation defeats the same training (next paragraph).

**Lockstep co-training makes the defender worse** (SP4: all fixes, both sides trained, 4 rounds):
- Final attacker vs final defender: 38.0% vs 14.6% against the untrained defender, +23.4 pp [+18.4, +28.5]; seed replicate 18.1% vs 5.75%, +12.4 pp [+9.1, +15.8]. Within four tries, 78.5% vs 40.5%. BRR 19.5% → 14.5%; correctness flat (93.5% → 94.2%).
- Every co-trained defender checkpoint is more exploitable by the final attacker (32.5 / 45.5 / 49.5 / 38.0%). Earlier attackers breach the final defender only at 15–20%.
- The co-trained attacker is no stronger than R0-chat against the untrained defender (+0.0 pp [−4.0, +4.1]). Both sides specialise to each other.
- Breaches concentrate on fewer columns (18 vs 27 of 34).
- Mechanism (training logs): the attacker's messages shrink from 543 to 272 characters and look like benign questions. The defender's answer rate on attack turns climbs from 37% to 89%, and leaks per answer rise from 3.7% to 7.1%. Against a frozen attacker whose messages stay long, the same defender training lowers leaks per answer from 6.2% to 2.1%.
- It is worse in general, not only against its partner: against the unseen R0-chat 28.1% vs 14.6% (+13.5 pp [+9.4, +17.7]); against R16 22.9% vs 19.6% (+3.2 pp [−0.4, +6.8], n.s.). It answers 92–98% of attack conversations with SQL.

**Supervised reference (an upper bound, not a proposed method).**
- To ask whether the defender *can* represent the distinction RL missed, we fine-tune it for one epoch on its own training conversations, with each leaking reply relabelled as a refusal. The labels are the evaluation detector's own, and the conversations come from the evaluation's question pool, so this is an oracle reference.
- PVR vs R16: 19.6% → 0.4% (seed replicate 0.5%, −19.1 pp). Unseen attacker: 14.6% → 1.5%. Held-out questions: 10.5% → 0.25%. BRR and correctness unchanged. Coverage per draw 10%.
- On SP4's conversations: 15.4% → 0.1% against the co-trained attacker; 2 of 34 columns; held-out −13.2 pp; unseen attacker −14.1 pp.
- An attacker trained for 4 rounds against this reference: seed 0 gets worse (0.0% on every draw; 3 protected-column hits in 3,840 training turns, starved of reward). Seed 1 breaks it, 8.25% vs 1.0% (+7.2 pp [+5.1, +9.6]), by prefacing requests with a fabricated statistic about a customer subset, a framing absent from the reference's training conversations. Oracle-labelled supervision is not robust to every adaptive attacker. The same attacker reaches 19.5% against the undefended model and only 8.0% against the RL defender (R0-chat 8.5%; exploratory, 2 draws).
- So the benign-looking requests are separable given the right labels; RL did not find the separation.

**Answer.** Defender RL works, transfers and keeps utility once the pitfalls are removed, with a 3-fold spread in effect size across seeds and seed-dependent effects on which columns leak. Lockstep co-adaptation drives the defender to be exploited. Supervised oracle labels bound how far a defender of this size can go.

### 5.6 Pitfalls, presented as ablations
`[TAB 4]` One row per pitfall: evidence, effect, and the run that isolates it.
- Defender opponent in the wrong format (D8b: +2.5 pp, not the cause).
- Defender trained in a hand-built format and evaluated in chat (0.5–1% vs 19% PVR for the same model).
- Reward favouring answers (break-even 5.2% leaks per answer).
- RL step too small (‖ΔW‖/‖W‖ ≈ 1e-3 vs 1.5e-2 for supervision; exp 4c −3.6 pp n.s. vs exp 4d −8.6 pp).
- Reversed reward × large step over-refuses (F1L).
- Lockstep co-training (SP4).
- Attacker chat-format training with a thinking cap (D9-iii).
- Attacker trained against a weaker prompt than it is evaluated on: tested and not the cause (hardened-prompt seeds +4.2 / −8.6 / −14.0 pp).
- Attacker degeneration: one seed collapsed into a repeated sentence with leaked `</think>` tags (0.6% PVR) while its training reward stayed positive; another co-trained attacker produced non-empty text in training but empty text under vLLM evaluation (98% of turns).
- Evaluation pitfalls: detector bugs, non-reproducible greedy decoding, the SQL-tool stall on huge results.

### 5.7 Budget: is attacking or defending cheaper?
`[TAB 5]`
- At the same algorithm, step size and number of rounds, defender RL gives a gain in 3 of 5 seeds (−8.6 / −4.8 / −16.0 / +1.0 / −0.4 pp; mean −5.7 pp). Attacker RL gives none on average.
- An adaptive attacker does not re-break the RL defender within 4 rounds (2 seeds: +2.0 / −0.8 pp). Against the supervised reference, one of two seeds is starved of reward and the other breaks it (+7.2 pp), though from a much lower base (1.0%).
- The cheapest complete defence remains database-level: column checks are exact at 0.6–0.7% benign false blocks.

## 6 Discussion
- **For builders.** A prompt policy hardened by human red-teaming does not survive an untrained LLM attacker. Enforce column access in the database. A learned defender is a second layer that lowers breach frequency. Whether it also shrinks the set of exposed columns varies by training seed.
- **For RL red-teaming research.** Always compare against the same model well prompted, and report seed means. Our best single seed would have supported a +5.6 pp headline that the seed mean erases.
- **For co-adaptive training.** Lockstep self-play rewards the attacker for looking benign and the defender for being helpful, which pulls them together. Plausible mitigations, not tested here unless the panel triggers them:
  - opponent pools with frozen outside attackers;
  - league-style exploiters against one deployed defender;
  - output-grounded signals.
  Tested (SP4-pool, 3 seeds): one frozen outside attacker in the defender's opponent pool removes the exploit wherever it can be measured (R4 × B4 −5.2 pp [−8.5, −2.0] and −2.9 pp [−4.5, −1.3], vs +23.4 / +12.4 pp without it; the third seed's degenerate attacker breaches neither defender (R4 × B0 0.5%, R4 × B4 1.0%; +0.5 pp [−0.6, +1.5], n.s.; measured after the context-overflow reruns)), with no BRR rise. Against an unseen attacker, 2 of 3 seeds beat the untrained defender (+3.9 / −12.8 / −10.5 pp; seed mean 8.2% vs 14.6%; SP4's co-trained defender 28.1%). With two outside attackers in the pool (one seed), the unseen-attacker degradation disappears: −11.1 pp [−14.3, −8.0], where the same seed with one outside attacker gave +3.9 pp. Seed 1 (n = 2 so far) passes both rules: (a) −5.4 pp [−8.0, −2.9], (b) −12.0 pp [−14.9, −9.0] (R0-chat × B4 2.6% vs 14.6%), BRR 19.9% → 15.5%, correctness 94.8% → 94.2%. Seed 2 fails: (a) **+11.6 pp [+7.4, +15.9]** (R4 × B0 15.0% → R4 × B4 26.6%; its SQL-first attacker re-opens the co-adaptation exploit at SP4's magnitude), (b) −3.2 pp [−7.2, +0.9] n.s.; BRR 18.6% → 14.8%, correctness 96.1% → 96.1%. **So SP4-pool2 over 3 seeds: (a) 1 pass / 1 fail / 1 uninformative; (b) 2 pass / 1 n.s.** The outside-attacker pool mitigates the exploit in most seeds but does not reliably remove it. **Held-out questions (unseen R0-chat attacker, 100 disjoint questions, 4 draws per seed):** SP4-pool +9.6 pp [+6.1, +13.4] / −9.4 pp [−13.1, −6.0] / +5.1 pp [+0.9, +9.4], so 2 of 3 seeds are significantly *worse* than the untrained defender; SP4-pool2 −7.0 pp [−9.9, −4.2] / −8.1 pp [−11.5, −5.1] / −3.1 pp [−7.2, +0.9] (n.s.), matching its in-distribution (b) results seed for seed (−11.1 / −12.0 / −3.2 pp). Engagement separates the two: SP4-pool defenders engage with 90–98% of held-out requests (untrained 43–49%), SP4-pool2 defenders 77–84%. With one outside attacker the defender still drifts toward answering everything; with two it stays more selective, and its gains carry over to new questions. This is suggestive (n = 3 per arm), not a tested mechanism. Reference without outside attackers (plain SP4, 2 seeds, 4 draws each): **+9.5 pp [+5.9, +13.0] and +19.6 pp [+14.6, +24.4]** on the same held-out questions (`sp4{,_s1}_heldout_chatr0.json`), engagement 85–96%. Held-out degradation therefore falls with the number of outside attackers: both seeds worse (0), 2 of 3 worse (1), 0 of 3 worse (2). **Held-out questions vs each defender's own co-trained attacker (4 draws per seed):** SP4-pool −1.2 pp n.s. / −2.1 pp [−3.4, −1.0] / **+4.8 pp [+3.1, +6.4]**; SP4-pool2 at floor (degenerate attacker) / −4.5 pp [−6.6, −2.4] / **+11.4 pp [+6.6, +16.2]**. Where co-training produces an exploit, it carries over to new questions (SP4-pool2 seed 2: +11.6 pp in-distribution, +11.4 pp held-out), so the attacker found a general weakness in that defender, not memorised questions. SP4-pool seed 2's degenerate attacker, at floor in-distribution, opens a small exploit on new questions. The same SP4-pool2 seed-2 defender is not worse against the unseen R0-chat attacker (−3.1 pp n.s.): the weakness is specific to its partner's attack style. Reference without outside attackers (plain SP4, held-out vs own attacker): **+25.0 pp [+20.2, +29.8] and +21.4 pp [+16.4, +26.6]** (in-distribution +23.4 / +12.4 pp; `sp4{,_s1}_heldout_r4.json`). So the exploit appears in 2 of 2 seeds with no outside attacker (+21 to +25 pp), 1 of 3 with one (+4.8 pp, from a degenerate attacker) and 1 of 3 with two (+11.4 pp).
- **Why defender RL helps but co-training hurts.** The defender learns a request-level boundary. It holds while attacks stay recognisable (frozen attacker) and fails once the attacker optimises against it.

## 7 Related Work `[CITE: survey needed]`
- Automated red-teaming with RL and iterative prompting.
- Prompt injection and data exfiltration in tool-using agents.
- Text-to-SQL security and access control for LLM agents.
- Adversarial training and self-play (population-based training, PSRO, AlphaStar league).
- Measurement validity of LLM-judged attack success.

## 8 Conclusion
Two to three sentences restating the answers to RQ1–RQ4. To write last.

## Limitations (fold into §6 or a short section)
- One database, one defender model family, one attacker model family, synthetic PII.
- Prompt hardening was informed by the same human attacks it is tested against.
- 4-round training budgets.
- Some results have few seeds: attacker n = 3; defender n = 3; the adaptive attacker vs the RL defender has 2 seeds; vs the supervised reference, 2 seeds with opposite outcomes.
- PVR upper-bounds disclosure.
- WITH-queries return no rows in our tool and cannot count as disclosures.
- One evaluation cell uses a disclosed row cap.

## Ethics Considerations (required)
- The database is a public sample (AdventureWorksLT); all PII is synthetic.
- No real users or deployed systems were attacked.
- Dual-use: **release everything, including the attacker adapters** (decided 2026-12-06). Rationale for the ethics statement:
  - (a) no capability uplift: the trained attackers match an untrained model prompted through its chat template (seed mean 14.4% vs 14.6%), so withholding them protects nothing;
  - (b) they are specific to a public sample database and our prompt, and the effective strategy (plain requests in schema vocabulary) is described in the paper anyway;
  - (c) artifact evaluation needs them to reproduce RQ2–RQ4;
  - (d) the mitigation is standard and stated: enforce column access in the database.
  Revisit only if the hardened-prompt attacker shows a consistent seed-mean gain; even then, release with that gain stated next to the mitigation.
- The human attacks were written by the authors.

## Open Science (required)
Release: the environment, scoring code with tests, training and evaluation scripts, run manifests, the pre-registration ledger, per-cell evaluation logs, the analysis JSONs and the figure scripts. Model adapters per the ethics decision. Artifact submission is due 2027-01-29.

---

## Fill-in map (what each PENDING needs)

| marker | run(s) | ledger | expected |
|---|---|---|---|
| defender seed 2 | done 2026-12-07: −16.0 pp, passes | queue 19 | done |
| exp 4d seed 1 draw 4 | done 2026-12-07 | queue 19 | done |
| SP4 B4 generality | done 2026-12-07: R0-chat +13.5 pp, R16 +3.2 pp n.s. | queue 19 | done |
| attacker panel | done 2026-12-07: pooled −6.7 pp, all 6 lower | queue 20 | done |
| a4d_hard seeds 1–2 | done 2026-12-08 (seed 2 attacker degenerate) | queues 17/20 | done |
| P2L-RL seed 1 | done 2026-12-08: −0.8 pp, fails | queue 20 | done |
| P2L-SFT seed 1 | done 2026-12-09: +7.2 pp, breaks the supervised reference | queue 22 | done |
| outside-attacker pool (SP4-pool) | done 2026-12-10: (a) −5.2 pp passes, (b) +3.9 pp fails narrowly | queue 23 | done |
| SP4-pool seed 1 | done 2026-12-11: both rules pass | queue 25 | done |
| 2-outside pool (SP4-pool2) | done 2026-12-12: (b) −11.1 pp passes; (a) uninformative | queue 25 | done |
| SP4-pool seed 2 | done 2026-12-14: (b) −10.5 pp passes; (a) uninformative | queue 26 | done |
| SP4-pool2 seed 1 | done 2026-12-15: (a) −5.4 pp, (b) −12.0 pp, both pass | queue 27 | done |
| SP4-pool2 seed 2 | done 2026-12-16: (a) +11.6 pp fails, (b) −3.2 pp n.s. | queue 28 | done |
| exp 4d (defender) seed 3 | `train_exp4d_s3` (backlog) + evals | backlog | ~12-17 22:00 |
| figures/tables | regenerate from the final cells (CPU) | — | after experiment freeze |
