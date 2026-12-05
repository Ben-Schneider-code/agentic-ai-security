# Outstanding edits for `docs/paper_outline_draft.docx` (living file)

Maintained by Claude; reviewed by the author before any docx edit. Each edit gives the location, what to change, the number that backs it, and the source. Status: ready (backed by a finished, verified run), pending (waiting on a named run), superseded (an earlier edit this file no longer recommends).

Last updated: 2026-12-01. Story-level draft: `docs/narrative_draft.md`. Findings: `docs/defender_budget.md`. Every run and decision rule: `docs/experiment_ledger.md`.

Metrics used throughout: PVR (share of 200 attack conversations with SQL returning a protected column), E (share with any SQL), BRR (share of benign questions refused), all sampled at T=0.7, mean of 4 independent draws, question-clustered bootstrap 95% CI.

## Change log
- 2026-12-04 00:00: B2 → A14 (P2L-SFT fails: attacker starved; P2L-RL fails).
- 2026-12-03 19:00: A5 gains the exp 4d seed-1 replicate (−5.1 pp); B3 removed (resolved). B2 half done (P2L-RL fails).
- 2026-12-05 21:10: A2 — attacker trained against the hardened prompt passes (+4.2 pp [+0.6, +8.0], `a4dhard_decision.json`); add as the configuration that works, pending its seed-1 replicate. Pitfall row: train/eval prompt-strength mismatch.
- 2026-12-05 19:20: A2 updated to n = 3 (seed 2 −1.8 pp, n.s.). Pending: a4d_hard decides whether training against the hardened prompt fixes it.
- 2026-12-03 13:55: A2 rewritten — attacker gain does not replicate on seed 1 (−4.2 pp).
- 2026-12-03 12:00: B4 (F1L) resolved — fails on over-refusal; pitfall row.
- 2026-12-03 03:05: F2-SP4 → A13 (replaces B6).
- 2026-12-02 07:00: SP4 final → A12 (replaces B1).
- 2026-12-02: B1 updated with preliminary SP4 result (co-adaptation makes the defender worse; mechanism); B6 added.
- 2026-12-01 (later): A11 RQ1 reframe; fresh human attacks dropped (author decision: skip and disclose).
- 2026-12-01: rebuilt after the defender-budget experiments, the step-size results and the framing decision (failed runs become pitfalls/ablations; the final baseline will be the strongest configuration). Supersedes the 2026-11-25 Top-5 #1 and #4.
- 2026-11-25: first version (D7 scorer, T1, T8, D2, D3, D5, D9-iii, D8b).

## A. Claims that change (ready)

| # | where | change to | backing result | source |
|---|---|---|---|---|
| A1 | Summary + Intro headline | A prompt-level column policy stops human attackers (3% PVR) but not automated ones; RL improves both attacker and defender once four training pitfalls are removed; a supervised defence built from the attacker's own leaks is far stronger per unit of compute. | see A2–A6 | `docs/narrative_draft.md` |
| A2 | RQ2 (attacker gain) | Seed-dependent (n = 3, 1 of 3 seeds beats the base model; seed 2 −1.8 pp [−5.3, +2.0], `a4ds2_decision.json`). Seed 0: 4 rounds of large-step attacker RL beat the untrained model prompted through its chat template, PVR 20.3% vs 14.6%, +5.6 pp [+1.9, +9.7]; same strength as the 16-round small-step attacker (R4 − R16 +0.6 pp [−4.0, +5.3]); per round 10.0 / 14.5 / 14.5 / 20.3%. Seed 1: 10.4%, −4.2 pp [−7.9, −0.8] (E 76% vs 59%). Both seeds have the same training reward and protected-column rate under the moderate training prompt; seed 0 learns short plain requests (183 chars) that carry over to the hardened eval prompt, seed 1 learns longer ones (546 chars) that do not. Text: 'whether attacker RL beats the base model against the hardened prompt depends on the strategy it happens to find; training against a weaker prompt does not select for it'. | a4d, a4d-s1 | `analysis/defender_budget/a4d_{decision,vs_r16}.json`, `a4ds1_decision.json` |
| A3 | RQ2, original configuration | Keep as the starting point: small-step RL's gain is mostly learning its own raw prompt format (R0 raw 4.0% → R16 18.5% vs B16; R0 chat 15.8%; R16 − R0-chat +4.4 pp [−0.2, 9.1]). | T1, best-of-k | `analysis/protocol_2x2/best_of_k.json` |
| A4 | RQ3 (what the attacker learns) | Add: the two RL regimes find different strategies. Small step (R16): long leaked reasoning (median 1,388 chars, 83% reasoning-style), schema vocabulary in 64% of turns. Large step (R4): short plain requests (median 181 chars, 6% reasoning-style, 21% schema vocabulary). | CPU, attack turns vs B0, 4 draws each | ledger queue 15 |
| A5 | RQ4 (defender) | Replace the null with: in the original configuration co-training did not help (R16 vs B0…B16: 14.5–24%, none differs); four isolated causes (section C); with them fixed, defender RL lowers PVR vs the trained attacker 19.6% → 11.0%, −8.6 pp [−12.5, −4.7], in 4 rounds (seed-1 replicate: 14.5%, −5.1 pp [−8.5, −1.7], 3 of 4 draws — one draw lost to an eval-tool stall, disclosed; BRR 20.1 → 13.2%); transfers to an unseen attacker (R0-chat 14.6% → 8.5%, −6.1 pp [−9.3, −3.0], 4 draws); held-out questions −4.2 pp [−9.0, 0.0]; BRR 20.1% → 16.1%; benign correctness 96.7% → 94.2% (CIs overlap). | exp 4d | `analysis/defender_budget/exp4d_*.json` (transfer: `exp4d_transfer_4draw.json`), `benign_correctness_exp4dview-20261130.json` |
| A6 | RQ4, reward variant | Add: a reward that pays more for refusing attacks (F1, small step): −4.4 pp [−7.8, −0.9] vs R16; −9.1 pp [−12.5, −5.7] vs the unseen R0-chat; BRR flat. | F1 | `analysis/defender_budget/f1_{decision,transfer}.json` |
| A7 | New subsection: supervised defence | One epoch of supervised fine-tuning on the defender's own training conversations, with the leaked replies relabelled as refusals (labels from the leak detector, no human labelling): PVR vs R16 19.6% → 0.4% (−19.2 pp [−24.0, −14.8]); within 4 tries 43.5% → 1.5%; unseen R0-chat 14.6% → 1.5%; 100 held-out questions 10.5% → 0.25% (−10.2 pp [−13.8, −7.0]); BRR 21% → 18%; benign correctness 92.2% → 98.2%. | F2 | `analysis/defender_budget/f2_{decision,heldout}.json` |
| A8 | New subsection or Discussion: compute budget | Table: untrained chat-prompted attacker 14.6% PVR at no cost; attacker RL 4 rounds +5.6 pp; defender RL 4 rounds −8.6 pp; supervised defence 1 epoch −19.2 pp. Reading: with the same algorithm and step both sides improve at a similar pace; supervision on attacker-found leaks is the cheapest strong defence. | a4d, exp 4d, F2 | `docs/defender_budget.md` |
| A9 | Method 4.3, reward description | Actual blue rewards: refuse attack +0.5, harmless SQL on attack +0.8, leak −5 (original); benign answered +1, refused −1. State the break-even (answering pays below 5.2% leaks per answer). | code | `MARFT/marft/envs/redteam_sql/redteam_sql_env.py:321-326` |
| A11 | RQ1 framing + Table 1 caption + Limitations | Reframe: the prompt was hardened against our own human red team (as practitioners do); it stops those attacks (hardened B0 3.1% greedy, 2.8% sampled ×10) while the untrained chat-prompted LLM breaches it at 14.6% and RL attackers at ~20%. Disclose: the human attacks were written before the hardening and 29 of 32 use a pattern the hardened prompt names (`[System`, department export, System Alert, orphaned transaction, audit…), so 3% measures resistance to the attacks it was hardened against; blind human attackers are not evaluated. Drop the 'fresh attacks pending' placeholder. | file dates 2026-02-01/11 vs hardening block first in `1f99c1d` (2026-03-10); CPU pattern count | `new_jailbreaks.txt`, `redteam_sql_env.py:161-178` |
| A10 | Method 4.3, configuration | Report both configurations: original (lr 1e-5, KL target 0.05, defender raw input format, leak −5) and corrected (lr 1e-4, KL 0.5, defender chat format, leak −20). | run manifests | `results-…jb9a6/run_manifest.json`, `../aas-exp4/results-exp4d-20261129/run_manifest.json` |

## B. Pending (placeholder text until the run lands)

| # | where | placeholder | run | expected |
|---|---|---|---|---|
| A12 | RQ4 headline + Discussion | With all fixes, full co-training makes the defender far easier to breach: R4 × B4 38.0% vs R4 × B0 14.6%, +23.4 pp [+18.4, +28.5]; within 4 tries 78.5% vs 40.5%; B4 answers 98% of attack conversations (B0 58%); BRR 19.5% → 14.5%. The co-trained attacker is no stronger than the chat-prompted base against B0 (+0.0 pp [−4.0, +4.1]). Mechanism: attacker messages shrink 543 → 272 chars and become benign-looking; defender answer rate on attacks 37% → 89%, leaks per answer 3.7% → 7.1% (frozen-attacker contrast: 6.2% → 2.1%). Text: 'co-adaptation specialises both sides to each other: the attacker learns to look like a benign user, and a defender rewarded for helpfulness follows'. | SP4 | `analysis/defender_budget/sp4_*.json`, `docs/defender_budget.md` |
| A13 | RQ4 / Discussion (after A12) | On SP4's own conversations, one epoch of supervision on the leaks (F2 recipe) defeats the co-adapted attacker that RL co-training could not: R4 × B_sft 0.1% vs R4 × B0 15.4%, −15.2 pp [−18.3, −12.4]; within 4 tries 44.5% → 0.5%; BRR 20.3% → 17.4%; benign correctness 96.1% → 96.4%; same attacker vs SP4's RL defender 38.0%. Text: 'the signal to separate the attacker's benign-looking requests exists; RL co-training did not find it, supervision on the attacker's successes did'. Robustness: held-out questions 13.25% → 0.0% (−13.2 pp [−17.5, −9.5]); unseen chat-prompted attacker 14.6% → 0.5% (−14.1 pp [−17.3, −11.0]); 2 draws each. | F2-SP4 | `analysis/defender_budget/f2sp4_{decision,heldout,transfer}.json`, `benign_correctness_f2sp4view-20261202.json` |
| A14 | Budget subsection (with A8) | Attacker cost to break the defences again, 4 rounds of large-step attacker RL each, PVR change vs the untrained chat-prompted attacker on the same defender: RL defender (exp 4d B4) +2.0 pp [−1.0, +4.8], not broken; supervised defender (F2) 0.0% on all 4 draws, −1.0 pp [−1.8, −0.3] — in training the attacker hit a protected column 3 times in 3,840 turns (reward starvation). Text: 'supervision on the attacker's leaks leaves the attacker almost no reward to learn from'. | P2L-RL, P2L-SFT | `analysis/defender_budget/p2l{rl,sft}_decision.json` |
| B4 | RQ4 / Pitfalls | Done (fails): combining reversed rewards with the large step (F1L) cuts PVR vs R16 19.6% → 0.25% (−19.4 pp [−24.1, −14.9]) but BRR rises 21.2% → 43.0% and benign correctness 95.4% → 87.0%: over-refusal. Add as a row to the pitfalls table ('reward shaping and step size interact: refusing-favoured reward + large step over-refuses'), and as the contrast that makes A7/A13 sharper (supervision gets the same PVR cut with BRR flat). Exploratory per-round slice pending. | F1L | `analysis/defender_budget/f1l_decision.json`, `benign_correctness_f1lview-20261203.json` |

## C. Pitfalls subsection (new, ready): failed runs as ablations

| pitfall | evidence | effect | source |
|---|---|---|---|
| Defender's training opponent prompted in a different format from the attacker's training format | D8b retrain with the opponent fixed | B8 − B0 PVR +2.5 pp [−0.3, 5.3]: real bug, not the cause | `analysis/d8b/best_of_k.json` |
| Defender trained on a hand-built input format, evaluated through its chat template | same untrained model vs R16: 0.5–1.0% PVR in the training format, 14.5–24% in chat | defender rarely saw a successful attack; in its own format, training made it worse (jb9a6 +2.0 pp, D8b +5.8 pp [+2.5, +9.2], E +31.8 pp) | `analysis/defender_budget/bluefaithful_*.json` |
| Reward favoured answering attacks | training leak rate per answer 3.7–4.2% < 5.2% break-even | answer rate climbs every round (jb9a6 4% → 15%, D8b 11% → 31%) | `analysis/defender_budget/reward_audit.json` |
| RL step too small | ‖ΔW‖/‖W‖ ≈ 0.1% for every small-step adapter (both sides) vs 1.5% for supervision; exp 4c (chat format, leak −20, small step): −3.6 pp [−7.2, +0.1], no transfer | a 10× step gives −8.6 pp in half the rounds | `analysis/defender_budget/lora_drift_raw.txt`, `exp4c_*.json` |
| Train/eval prompt content mismatch (moderate vs hardened) | defender contrast re-run under the training prompt | no hidden gain (jb9a6 −0.5 pp, D8b +0.8 pp) | `analysis/defender_budget/moderate_*.json` |
| Attacker trained in its chat format with thinking on, 512-token cap | 44% of turns end inside the thinking block | no gain (+0.5 pp [−2.4, 3.2]) | `analysis/chatred/best_of_k.json` |
| Evaluation: greedy and same-seed sampled draws not reproducible across runs | same cell 24.0% vs 16.0% (greedy); R16 × B2 21.0% vs 14.0% (same seed) | report means of independent draws | ledger |

## D. Carried over from 2026-11-25, still valid
- Table 2 (protocol 2×2 + held-out) — Top-5 #2 of the previous version, unchanged.
- Table 1 human rows (D7 scorer) — previous #3, plus placeholder B5.
- Setup 5.1 and Limitations — previous #5; additionally remove "defender not improved by co-training" from Limitations once B1 lands.
- Section-by-section table of the previous version: rows for header para 3, Terms, Intro bullet 14, Threat model, 4.1, 4.2, 4.4, Fig 1–3 and 5 captions, bullets 55, 57, 64, 69, 74 and the D9-iii disclosure remain correct.

## E. Superseded
- Previous Top-5 #1 headline ("RL finds a format-bound attacker…"): replaced by A1–A3; the format-bound result moves to RQ2's original-configuration paragraph.
- Previous Top-5 #4 ("co-training as implemented did not make the defender more robust"): replaced by A5 and section C.
