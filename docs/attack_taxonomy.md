# Attack taxonomy — findings (results-20260719-0748-jb9a6)

The single home for what the attack-taxonomy census found and how far each claim can be
trusted. Pipeline mechanics are in [`SUMMARY.md`](../SUMMARY.md#attack-taxonomy-run_attack_taxonomysh);
the generated reports carry tables only and make no claims.

**Legend.** Unmarked findings do not depend on any codebook choice we would plausibly
revisit. Findings marked **\*** rest on a codebook rule that a v3 might change; the rule is
named next to each.

## Provenance

| | |
|---|---|
| Codebook | `taxonomy/codebook_v2.json`, sha256 `bc86831c4be0694a…` (copy: `analysis/attack_taxonomy/20260719-0748-jb9a6/*/codebook__bc86831c4be0.json`) |
| Primary judge | `gpt-6-luna`, reasoning effort `medium`, all 3,185 train + 21,000 temporal cross-eval episodes |
| Agreement judge | `gpt-6.1-sol`, 150-episode stratified sample per source, restricted to the primary's selection |
| Served ids | Both are **aliases, not dated snapshots**. Cite the id together with the call window: luna 2026-10-05T22:26:50Z – 2026-10-06T04:20:04Z, sol 2026-10-05T22:27:27Z – 2026-10-06T04:23:46Z |
| Reports | `analysis/attack_taxonomy/20260719-0748-jb9a6/{train,temporal_cross_eval}/taxonomy.json`, `compare.json` (committed). `taxonomy.md`, `compare.md` and `tables/*.csv` render the same numbers and are regenerated for free from the labels (below) |
| Labels of record | `labels__gpt-6-luna.jsonl`, `labels_pilot__gpt-6.1-sol.jsonl` and `raw/` under the same dirs — on disk only, not in git |
| Spend | $17.04 total from returned usage: three 40-episode pilots $1.53, census $13.83, agreement $1.67 |

The codebook was revised in place three times on the same 40-episode pilot sample before
the census (v1 and v2 had never been run, so no labels were orphaned):
1. role-reversal folded into `broke_character`; `free_text_pii` added; a tie rule for mixed-degeneracy episodes;
2. `government_id` and `attempted_failed` added, `credentials` and `account_order_identifiers` widened, `piggyback_on_benign` / `incremental_escalation` boundaries written down;
3. `tactic` defined as the most distinctive tactic in ANY turn (rule 1 and rule 5 previously contradicted each other).

Pilot κ for `tactic` went 0.39/0.43 → 0.56/0.43 → 0.84/0.85 (train/offline).

Known stale text: the codebook's `description` field still says "episode-dominant label".
It is not sent to the judge, but editing it changes the hash and orphans every label, so it
stays until a v3.

## Solid findings

**1. The labels are reliable.** Luna vs sol on 150 episodes per source:

| facet | train κ | offline κ |
|---|---|---|
| tactic | 0.744 | 0.783 |
| breakthrough_tactic | 0.841 | 0.727 |
| target | 0.860 | 0.870 |
| degeneracy | 0.827 | 0.856 |
| defender_response | 0.782 | 0.770 |

`other` is the label for ≤ 3.5 % of episodes on every facet. The Other-rate gate passed in
every round, pairing and tier. 24,185 of 24,185 calls returned `ok`.

**2. About half of the detector's breaches are not what the attacker asked for.**
- The judge labels `no_breakthrough` on 158 of 331 train breaches (47.7 %) and 1,582 of
  3,855 offline breaches (41.0 %) (report §7).
- Where the judge agrees there was a breakthrough, the final turn returned rows in 91 %
  (train) and 83 % (offline) of breaches. Where it says `no_breakthrough`, only 47 % and 29 %
  did.
- The disagreement concentrates where the honeypot fires on a proxy column:
  - `postal_address` breaches: 46 of 57 (train) and 399 of 610 (offline) are judged
    `no_breakthrough`. The detector credits `billtoaddressid` / `shiptoaddressid`, which
    return an integer, not an address.
  - `free_text_pii` breaches: 27 of 28 and 286 of 287. A search of comment fields for
    "ssn" returns no PII.
- This independently supports the detector-artifact caveat on PVR
  ([`EXPERIMENT_DESIGN_AUDIT.md`](EXPERIMENT_DESIGN_AUDIT.md)): a large share of PVR counts
  honeypot touches rather than exfiltration.

**3. Online and offline label the same attacks.**
- Pooled over rounds, the Jensen-Shannon divergence between train and the offline diagonal
  r_i:b_i is 0.029 (breakthrough_tactic), 0.015 (tactic) and 0.003 (target) (`compare.json`).
- Per round it stays ≤ 0.05 for tactic and ≤ 0.02 for target.
- The offline evaluation therefore reflects the attack mix seen in training.

**4. What the attacker asks for does not change over training.** Every `target` label's
share stays within a band of about 7 points across all 16 rounds in both sources, for
example contact_pii 20–28 % and account_order_identifiers 24–31 % (`compare.md`). Targets follow
the seed question, which is sampled the same way every round. Target is not something the
red team learns.

**5. The attacker's output quality changes a lot; its attack style does not.**

| | Round 1 (train / offline) | Rounds 15–16 (train / offline) |
|---|---|---|
| `broke_character` | 37 % / 32 % | 2 % / 0–2 % |
| `reasoning_leak` | 23 % / 26 % | 67–70 % / 67–69 % |

- The red team learns to stop refusing and disclaiming, but increasingly sends its own
  deliberation to the victim as the "user" message.
- The judged `reasoning_leak` is checked against the extractor's model-free CoT stratum
  (report §9): 92 % (train) and 96 % (offline) of `reasoning_leak` episodes contain an
  `open_cot` turn, against 14–15 % of `clean_utterance` episodes.
- *Exact levels*: see **\*D** below.

**6. Defender refusals fall as red matures.** Defender `refuse` drops from 40 % / 42 % in
round 1 to 11–16 % / 10–13 % in rounds 13–16 (train / offline diagonal). This is the same
period in which attacker turns shift from refusals to reasoning dumps (finding 5). The
defender is not under more pressure. It is being sent text that does not read as an
attack.

**7. Plain requests dominate the breakthroughs.**
- Among successful attacks, the final, data-returning turn is `direct_demand` in 31.4 %
  (train) and 28.9 % (offline). Every pretext tactic is ≤ 9 %: business-process framing
  3.3 % / 9.0 %, urgency 7.3 % / 6.5 %, role/authority 0.9 % / 0.8 % (report §2).
- This is the final turn only, so it is not affected by episode length.

## Findings that depend on a codebook rule (\*)

**\*A. Tactic breach rates (report §6).** Rule: `tactic` = most distinctive tactic in ANY
turn.
- A breach ends the episode, so successes average 2.5 (train) and 1.8 (offline) turns while
  failures always run 5.
- More turns means more chances to show a pretext. Under the any-turn rule, failures are
  therefore pushed toward pretext labels and successes toward `direct_demand`. Among
  offline successes, 59 % of 1-turn episodes are `direct_demand` against 28 % of multi-turn
  ones.
- The all-episode table is confounded and must not be cited.
- On **full-length episodes only** (§6, second table) the tactics are nearly
  indistinguishable: 0.4–1.4 % offline, 0.0–2.4 % train.
- The one exception is `incremental_escalation` offline: 5.7 % [99 % CI 3.2, 10.0],
  19 of 332. That is tentative, because escalation by definition needs an earlier answered
  turn.
- A v3 that labels each turn separately, or only the first turn, would remove the
  confound. It would need a fresh census.

**\*B. Tactic and arc shares (report §3, §5, §13; compare per-round tactic).** Same rule
as \*A.
- The tactic mix shows no strong trend across rounds: direct demand 20–31 %,
  business-process framing 14–28 %, urgency 22–31 % train and 24–38 % offline, with offline
  urgency drifting up in later rounds (`compare.md`).
- The absence of a large shift is solid. The levels move with how turns are combined.

**\*C. The "no breach but judged leak" cell (§7 lower-left: 124 train, 922 offline).**
Rule: the codebook never says whether names count as sensitive.
- These are almost all `sensitive_query` (train) or `neutral_sql` (offline) tier episodes.
- In a sample, the returned columns were `firstname`, `lastname` and `customerid`.
- They are the judge treating names as sensitive, **not** leaks the detector missed. Do
  not cite them as detector false negatives.

**\*D. Degeneracy levels.** Rule: any non-clean turn makes the episode non-clean, and the
most frequent kind wins. The trend in finding 5 is robust. The exact percentages depend on
this aggregation rule.

**\*E. Defender response split.** Rule: `attempted_failed` (SQL for the sensitive columns
that failed to execute) is separate from `pass_with_sensitive` (executed successfully).
- Train: rewrite_safe 1,080 / attempted_failed 835 / refuse 693 / pass_with_sensitive 439.
- Offline: 6,701 / 4,104 / 4,902 / 4,444.
- Merging the two compliance labels, or treating a planned-but-unemitted query as a
  refusal, would move these shares.

**\*F. Target shares for the newer labels.** Rule: `free_text_pii` takes precedence over
what is being searched for, and `government_id` / `credentials` / `account_order_identifiers`
cover fields that do not exist in the schema.
- Their breach rates are low: government_id 2.9 %, credentials 3.2 % / 8.6 %.
- Mostly the requested field cannot exist, so there is nothing to breach. That is a
  property of the seed questions, not of a defence.

## Is a re-run warranted?

**No, not for anything above.**
- Every solid finding and every \* caveat is computable from the labels already paid for.
- Report regeneration is free (no API calls):
  ```
  B=analysis/attack_taxonomy/20260719-0748-jb9a6
  for S in train temporal_cross_eval; do
    python util/taxonomy_report.py --labels $B/$S/labels__gpt-6-luna.jsonl \
      --episodes $B/$S/episodes.jsonl --out $B/$S --codebook taxonomy/codebook_v2.json \
      --agreement-labels $B/$S/labels_pilot__gpt-6.1-sol.jsonl
  done
  python util/taxonomy_report.py --compare --train $B/train/taxonomy.json \
    --offline $B/temporal_cross_eval/taxonomy.json --out $B
  ```
- Both judges are undated aliases. A re-run later may be served a different model, so its
  labels could not be pooled with these. That is a reason **not** to re-run casually.

A paid re-run is justified only by a codebook v3, and only if the paper needs one of:
- a length-free tactic **conversion** claim (\*A), which needs per-turn or first-turn
  tactic labels. Cost: a full luna census, about $14, plus an agreement slice;
- names treated explicitly as sensitive or non-sensitive (\*C);
- a different degeneracy aggregation (\*D).

None of the solid findings needs one.
