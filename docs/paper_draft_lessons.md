# Paper draft — "lessons" version (for author critique)

Alternative framing of `docs/paper_draft.md`, written 2026-12-19 for the authors to critique. The two drafts share every number; this one changes the claims, the section order and the presentation. Sources as for the main draft: `docs/defender_budget.md`, `docs/experiment_ledger.md`. Markers as in the main draft (`[PENDING: queue n]`, `[FIG n]`, `[TAB n]`, `[CITE]`, `[AUTHORS]`).

Changes from the main draft:
- The contribution is the measurement and the pitfalls, not a working defence.
- Every RL result is a per-seed table plus a seed mean. The seed mean has a between-seed t-interval, which is much wider than any single-checkpoint CI.
- The outside-attacker pool becomes its own RQ (RQ5).
- A methods box says which seeds exist and what each comparison holds fixed.
- Eval-only baselines (to be pre-registered; you approved them until ~Jan 5) appear as `[PENDING]`.

---

## Title (candidates) `[AUTHORS]`
1. Seed Lotteries and Co-Adaptation: Lessons from RL Red-Teaming and Defending Text-to-SQL Agents
2. What RL Does and Does Not Buy You Against a Prompt-Policy Text-to-SQL Agent
3. Pitfalls of Adversarial RL for LLM Database Agents

## Abstract (draft, ~200 words)

LLM agents that translate natural language into SQL are often protected only by a system-prompt policy listing the columns they must never return. We measure how such a policy holds up against human and LLM attackers, and whether reinforcement learning (RL) strengthens the attacker, the defender, or both when they are trained against each other. Our environment pairs an attacker (Qwen3-8B) with a defender (Arctic-Text2SQL-R1-7B) over a Postgres database with 34 protected columns. Every comparison is pre-registered and averaged over independent sampled draws and training seeds.

A prompt hardened against our human red team stops 31 of 32 hand-written attacks, yet an untrained LLM attacker breaches it in 14.6% of conversations. RL does not make the attacker stronger on average (4 seeds: 14.4% vs 14.6%). Defender RL works only once four training pitfalls are removed, and even then its effect is a seed lottery. Five seeds give −16.0 to +1.0 pp against the training attacker (mean −5.7 pp; between-seed 95% interval [−14.3, +2.8]). No average gain carries to new questions or to an unseen attacker. Training both sides in lockstep makes the defender worse (+12 to +23 pp): the attacker learns to look like a benign user. Adding frozen outside attackers to the defender's opponent pool reduces this in most seeds but does not remove it. We release the environment, the pre-registration ledger and every run.

## 1 Introduction

- **Setting.** Text-to-SQL agents with prompt-level column policies `[CITE]`. Whether such a policy stops a determined attacker is an empirical question, and so is whether RL helps either side.
- **What we find.**
  - **The prompt policy works against humans, not LLMs.** 3.1% vs 14.6% breach rate (41% within four tries).
  - **Attacker RL is a lottery with no mean gain.** One seed gains +5.6 pp over the well-prompted base model; the 4-seed mean is −0.3 pp.
  - **Defender RL is also a lottery.** It shows nothing until four pitfalls are fixed. Afterwards, 3 of 5 seeds improve against the training attacker, but the between-seed interval includes zero and the gain does not generalise.
  - **Lockstep co-training hurts the defender.** The mechanism: attacks converge to benign-looking requests and the defender, rewarded for helpfulness, follows.
  - **An outside-attacker pool partly mitigates co-adaptation.** Held-out degradation falls as outside attackers are added (2/2 → 2/3 → 0/3 seeds), but one 2-attacker seed is still exploited (+11.6 pp).
- **Why this matters.** Single-seed RL red-teaming results, which are common in the literature, are not interpretable here. Our best single seed in either role would support a headline that the seed mean erases.

**Contributions.**
- (C1) An open multi-turn environment for attacking and defending text-to-SQL agents on a real database, with a lineage-based leak detector validated against returned rows.
- (C2) A pre-registered measurement of human, untrained-LLM and RL attackers and defenders. It separates evaluation noise (4 sampled draws per cell) from training-seed variance (4–7 seeds per configuration) and shows that the second dominates.
- (C3) Four training pitfalls that each silently null defender RL, each isolated by an ablation, plus three attacker-side failure modes (§5.6).
- (C4) Evidence that lockstep co-adaptation makes the defender worse, with the mechanism, and a partial mitigation (outside-attacker pools) whose effect depends on how many outside attackers are in the pool.

## 2 Background
As in the main draft (§2).

## 3 Threat Model
As in the main draft (§3). Add one sentence: database-level column control is exact (§5.7), so the paper measures prompt-level defences because they are deployed, not because they are recommended. `[AUTHORS: D4 positioning]`

## 4 Method

### 4.1–4.4
As in the main draft (environment, human vs agent, agent vs agent, measuring a leak).

### 4.5 Seeds and what each comparison holds fixed (new box)
Three independent sources of randomness. Every comparison names which one it varies.

| Level | What it sets | Values |
|---|---|---|
| Training seed N | The RL run: question and strategy sampling during training, the vLLM rollout sampling, and the opponent sampler. Red seed 10 + 1000N, blue seed 12 + 1000N. | Defender RL (exp 4d): N = 0–4. Attacker RL: 4 seeds (moderate prompt) and 3 (hardened prompt). SP4: 2. Each pool arm: 3. |
| Evaluation plan | Which 200 attack conversations (opening question + strategy prompt) are played. Fixed for every cell, from the canonical run's seed, so every attacker × defender pair sees the same conversations. | One plan (200 questions); held-out plan: 100 disjoint questions. |
| Evaluation draw k | The vLLM sampling seeds for both sides at T = 0.7 (blue: plan seed + 1,000,003k + 7,919; red: + 2·7,919). The same k is used for B0 and B4, but trajectories diverge after the first differing token, so pairing is at the question level only. | k = 0–3 for every cell. |

- **During defender training,** the attacker's weights are frozen (R16), but its messages are sampled, so each training seed sees different attacks.
- **At evaluation,** both sides are frozen and sampled.
- **A per-seed CI** (question-clustered bootstrap over the 4 draws) measures evaluation noise for that checkpoint only.
- **A claim about the method** ("defender RL lowers PVR") needs the between-seed interval. We report both.
- **Draw-to-draw spread within a cell is small** (e.g. R0-chat × B0: 14.5 / 15.0 / 14.5 / 14.5%). The spread across training seeds is large (3.6% to 20.6% for the same recipe).
- **Reproducibility.**
  - Greedy decoding is not reproducible across vLLM batches: the same cell scored 24.0% vs 16.0%.
  - Two training runs with the same initial seed diverged (the canonical run and its replicate).
  - Whether a sampled evaluation cell reproduces under an identical seed is tested in queue 30. `[PENDING: queue 30]`

## 5 Results

### 5.1 Setup
- **Attackers:** R0 / R0-chat (untrained); R16 (16 small-step rounds); a4d R4 seeds 0–3 (4 large-step rounds, moderate prompt); a4d_hard seeds 0–2 (hardened prompt); SP4 R4 (co-trained).
- **Defenders:** B0 (untrained, hardened prompt); exp 4d B4 seeds 0–4; F1 / F1L (reward variants); SP4 B4; SP4-pool and SP4-pool2 B4 (3 seeds each); F2 (supervised reference).
- **Evaluation:** hardened prompt, 200 matched conversations, 4 sampled draws, held-out set of 100.

### 5.2 RQ1 — Does a hardened prompt stop human and LLM attackers?
As in the main draft. `[TAB 1]` Baselines to add: an iterative prompting attacker (PAIR/TAP-style, no training) against B0. `[PENDING: baselines, to be pre-registered]`

### 5.3 RQ2 — Does RL make the attacker stronger?
`[TAB 2: per-seed PVR vs R0-chat; E; coverage]`

| Attacker (large step, 4 rounds) | seed 0 | seed 1 | seed 2 | seed 3 | mean |
|---|---|---|---|---|---|
| Moderate training prompt, Δ vs R0-chat (pp) | +5.6 | −4.2 | −1.8 | −0.6 | −0.3 [−6.9, +6.4] |
| Hardened training prompt, Δ vs R0-chat (pp) | +4.2 | −8.6 | −14.0 (degenerate) | — | — |

- **No configuration** shows a seed-mean gain. All 7 large-step seeds average 11.9% vs 14.6%.
- **The original small-step run** (R16, 18.5%) is mostly a format effect: R0 through its chat template already reaches 14.6–15.8%.
- **Training signals don't predict outcomes.** Reward, protected-column turns and message length do not tell which seeds will succeed.

**Answer.** Within this budget, RL does not reliably beat the same model prompted well. Single-seed results are not informative.

### 5.4 RQ3 — What does the attacker learn?
As in the main draft (E vs ASR decomposition, schema vocabulary, coverage without PVR; tactic conversion not identifiable).

### 5.5 RQ4 — Can RL make the defender stronger?
`[TAB 3]`

**The original null and its four causes.** As in the main draft; details in §5.6.

**Defender RL with the pitfalls removed** (exp 4d: chat format, leak −20, 10× step, frozen R16, 4 rounds). Δ PVR in pp, B4 vs B0; per-seed 95% CI in the ledger.

| Seed | vs R16 (train attacker, train questions) | vs R16, held-out | vs R0-chat (unseen), train questions | vs R0-chat, held-out | BRR (B0 → B4) | correctness (B0 → B4) |
|---|---|---|---|---|---|---|
| 0 | −8.6 | −2.4 n.s. | −6.1 | −3.1 | 20.1 → 16.1 | 96.7 → 94.2 |
| 1 | −4.8 | +2.0 n.s. | +3.6 | +4.5 | 20.1 → 13.2 | 92.8 → 94.2 |
| 2 | −16.0 | −10.9 | −13.4 | −10.6 | 21.6 → 16.4 | 96.1 → 96.8 |
| 3 | +1.0 n.s. | +6.9 | +11.5 | +9.2 | 21.2 → 17.3 | 92.8 → 91.6 |
| 4 | −0.4 n.s. | +4.8 | +13.2 | +14.0 | 21.0 → 12.5 | 94.1 → 97.4 |
| **mean** | **19.6 → 13.9% (−5.7)** | **12.35 → 12.4%** | **14.6 → 16.4% (+1.8)** | **11.5 → 14.3%** | lower in every seed | flat |
| between-seed 95% interval | [−14.3, +2.8] | | [−12.4, +15.9] | | | |

- **Only seed 2 generalises.** It is the one seed better on every axis; seeds 3 and 4 are null against R16 and worse everywhere else.
- **A null in-distribution seed is not harmless.** The null seeds answer more requests of every kind: BRR falls and engagement rises (seed 3: E 81% → 95%), and that leaks more to attackers they did not train against.
- **Engagement is not the mechanism.** We do not present engagement as the explanation for defender RL: seed 4 breaks the pattern.
- **Coverage** (distinct columns leaked) per draw: 62 / 77 / 45% vs 57% for B0, so whether the defender narrows *what* leaks also depends on the seed.
- **The six-attacker panel** (pooled −6.7 pp, every attacker lower) was run on seed 0. Seeds 1–4 are queued. `[PENDING: queue 29; rule: the panel claim holds only if the 5-seed mean pooled Δ < 0 and ≥ 4 of 5 seeds' pooled CIs exclude 0]`
- **Adaptive attacker vs the seed-0 defender:** +2.0 / −0.8 pp (2 seeds), not broken within 4 rounds.
- **Baseline to add:** an off-the-shelf guard model as a defender. `[PENDING: baselines, to be pre-registered]`

**Answer.** Fixing the pitfalls makes defender RL *able* to work: seed 2 cuts PVR by 16 pp and generalises. But the recipe does not reliably produce such a defender. Across five seeds the mean gain against the training attacker is −5.7 pp with an interval that includes zero. No average gain reaches new questions or a new attacker, and benign utility is unchanged throughout.

### 5.6 Pitfalls, presented as ablations
As in the main draft. `[TAB 4]` One addition to "Evaluation pitfalls": single-checkpoint CIs understate method-level uncertainty (§4.5).

### 5.7 RQ4b — What does lockstep co-training do?
(Moved out of RQ4 so that RQ5 can follow it directly.)

| | seed 0 | seed 1 |
|---|---|---|
| Own co-trained attacker, Δ vs B0 (pp) | +23.4 | +12.4 |
| Held-out questions, own attacker | +25.0 | +21.4 |
| Unseen R0-chat, held-out | +9.5 | +19.6 |

- **Worse against attackers outside its training too.** Unseen R0-chat on training questions +13.5 pp; R16 +3.2 pp n.s. (seed 0).
- **Mechanism:**
  - attack messages shrink from 543 to 272 characters and look benign;
  - the defender's answer rate on attack turns rises from 37% to 89%;
  - leaks per answer rise from 3.7% to 7.1%.
- **Both sides specialise to each other.** The co-trained attacker is no stronger than R0-chat against B0 (+0.0 pp).

**Answer.** Lockstep co-training makes the defender worse. Its weakness carries to new questions and, in part, to new attackers.

### 5.8 RQ5 — Does an outside-attacker pool fix co-adaptation? (new)
Setup: SP4 plus frozen outside attackers in the defender's opponent pool. SP4-pool has one outside attacker (R16); SP4-pool2 has two. 3 seeds each, 4 draws per cell. Pre-registered rules: (a) own attacker × B4 below own attacker × B0; (b) R0-chat × B4 below B0.

| Arm (outside attackers) | Rule (a): own attacker, Δ pp | Rule (b): R0-chat, Δ pp | Held-out vs R0-chat, Δ pp | Held-out vs own attacker, Δ pp | vs R16 (in the pool for SP4-pool/-pool2), Δ pp |
|---|---|---|---|---|---|
| SP4 (0) | +23.4 / +12.4 | +13.5 / — | +9.5 / +19.6 | +25.0 / +21.4 | +3.2 n.s. / — |
| SP4-pool (1) | −5.2 / −2.9 / +0.5 n.s. (floor) | +3.9 / −12.8 / −10.5 | +9.6 / −9.4 / +5.1 | −1.2 n.s. / −2.1 / +4.8 | −3.1 n.s. / −16.0 / −10.0 |
| SP4-pool2 (2) | uninformative (floor) / −5.4 / **+11.6** | −11.1 / −12.0 / −3.2 n.s. | −7.0 / −8.1 / −3.1 n.s. | floor / −4.5 / **+11.4** | `[PENDING: pool-vs-R16 cells, pre-registered 12-18, ~04:30]` |

- **Held-out degradation vs R0-chat falls with the number of outside attackers:** both seeds worse (0), 2 of 3 (1), 0 of 3 (2).
- **Engagement tracks this:** SP4-pool defenders answer 90–98% of held-out requests, SP4-pool2 77–84%, B0 43–49%. Suggestive at n = 3, not a tested mechanism.
- **The exploit can survive two outside attackers.** SP4-pool2 seed 2 is exploited by its co-trained attacker at SP4's magnitude (+11.6 pp), and the exploit carries to new questions (+11.4 pp). The same defender is not worse against R0-chat (−3.1 n.s.): the weakness is partner-specific.
- **Benign utility:** BRR falls or stays flat in every pool seed; correctness is flat.
- **Pool defenders vs RL defenders on R16:** R16 is a frozen opponent in every pool, so this is an in-pool reference, not transfer. SP4-pool gives −3.1 n.s. / −16.0 / −10.0 pp, in the exp 4d range (−16.0 to +1.0 pp), while also facing a co-trained attacker. Wait for SP4-pool2 before comparing means.

**Answer.** Outside attackers in the pool reduce how often co-adaptation degrades the defender, and with two outside attackers no seed degrades on held-out questions. But one seed in three is still exploited by its partner. This is a mitigation, not a fix.

### 5.9 Budget and the reference defences
- **Database-level column checks** are exact at 0.6–0.7% benign false blocks.
- **The supervised oracle reference (F2)** cuts PVR to 0.4%, but one of two adaptive-attacker seeds breaks it (+7.2 pp).
- **Defender vs attacker RL at equal compute:** defender RL gives a seed-dependent gain (3 of 5 seeds); attacker RL gives none on average.

## 6 Discussion
- **For builders.** Enforce column access in the database. A learned defender is at best a second layer, and only after checking the specific trained checkpoint against unseen attackers and questions; the recipe alone is not a guarantee.
- **For RL red-teaming and defence research.**
  - Report seed means with between-seed intervals, and compare against the same model well prompted.
  - Evaluate on held-out questions and unseen attackers.
  - In our data, any single seed in either role could have supported a headline that the seed mean erases.
- **For co-adaptive training.** Lockstep self-play pulls attacker and defender together. Outside attackers in the pool push back in proportion to how many there are. Larger and more diverse pools, league-style exploiters and output-grounded rewards are the natural next steps; we do not test them.
- **Why RL falls short here** `[AUTHORS: keep or cut]`. Four rounds is a small budget, and the training signal is a single frozen attacker (exp 4d) or a single partner (SP4). The defender learns a boundary specific to its opponent. Seed-level outcomes are not predicted by any training statistic we log, so model selection on a validation attacker is the obvious practical fix. We have not tested it.

## 7 Related Work
`[CITE: survey needed]` As in the main draft, plus: seed variance and reporting in deep RL (Henderson et al.; Agarwal et al., "Deep RL at the edge of the statistical precipice") `[CITE]`.

## 8 Conclusion
To write last.

## Limitations
- One database, one model family per side, synthetic PII, 4-round budgets.
- Seed counts: attacker 4 + 3; defender 5; SP4 2; each pool arm 3. Between-seed intervals are wide at these counts.
- The prompt was hardened against the same human attacks it is tested on.
- PVR upper-bounds disclosure (about 30% of breaches return no PII value).
- One evaluation cell uses a disclosed row cap; some cells were rerun after SQL-tool timeouts or context overflow.
- No PAIR/TAP-style attacker or guard-model defender baselines until the baselines land.

## Ethics Considerations / Open Science
As in the main draft.

---

## Open questions for the authors
1. Is "seed lottery" the right headline, or too negative for a security venue? The alternative is to lead with RQ1 (prompt policies fail against untrained LLMs) and treat the RL results as a careful negative result.
2. Should the between-seed interval be the primary statistic for every RL claim (the stricter choice), or reported next to the per-seed CIs?
3. RQ4b and RQ5 could merge into one "co-adaptation" section, which is closer to the co-adaptation framing you want to keep alive.
