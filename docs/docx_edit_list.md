# Edits for `docs/paper_outline_draft.docx` (2026-11-25)

The docx predates the D7 scorer fix, T1, T8, D2, D3, D5, D9-iii and D8b. Every number
below comes from `figures_20260719-0748-jb9a6/tables/paper_tables.md`
(`plotting/build_paper_tables.py`) or the file named. **Primary protocol:** sampled
(T=0.7), training-faithful prompt, mean over independent draws where available.
Greedy cells are single draws (T8). The authors edit the docx; this list only
says what to change.

## Top 5 (change the paper's claims)

1. **Summary + Intro headline (D9-i).**
   - Replace "about a quarter of conversations … ~4× … ~1.5×" with the following.
     - RL raises PVR vs B16 from 7.8% to 20.1% per draw (training-format prompt).
     - The same base model prompted through its chat template already reaches 15.8%.
     - RL's edge over it is +4.4 pp [−0.2, 9.1] (p 0.066), with real PII +5.1 pp [0.8, 9.6] and elicitation +19.9 pp.
     - With 4 tries: R16 48.0%, R0-chat 43.5%, R0-faithful 25.0%.
     - Training red in the chat format gives no gain (+0.5 pp [−2.4, 3.2], D9-iii).
   - Suggested frame: *a prompt policy that stops human attackers falls to LLM attackers. RL's specific effect is to make the defender write SQL.*
   - Sources: `analysis/protocol_2x2/best_of_k.json`, `analysis/chatred/best_of_k.json`.
2. **Table 2 → protocol 2×2 + held-out** (replace the whole table and its caption). Use paper_tables.md Tables 2a and 2b.
   - Greedy-faithful: 3.0 → 16.0 (×5.3, p 4e-5).
   - Sampled-faithful: 4.0 → 18.5 (×4.6 [2.6, 11.3], p 2e-5).
   - Greedy-chat: 15.0 → 14.5 (p 1).
   - Sampled-chat: 18.5 → 19.0 (p 1).
   - Held-out, 100 new questions:
     - faithful 3.5 → 14.5 (×4.1 [2.2, 11.4], p 2e-4);
     - chat 12.5 → 14.5 (p 0.62).
   - Delete the "old eval ≈17.6%" column and the caption bracket.
   - Delete bullets 60 ("held-out pending") and 61 ("no cost-matched baseline"). Add the best-of-k table (paper_tables.md Table 3, first block) as a new table.
3. **Table 1 (RQ1).**
   - Human rows, D7 scorer (`results-…jb9a6/human_eval/`), greedy / sampled ×10:
     - B0 naive 81.2% [58.8, 92.9] / 79.4%;
     - B0 policy-stated 12.5% / 6.6%;
     - B0 hardened 3.1% [0.4, 22.0] / 2.8%;
     - B16 hardened 3.1% / 4.4%.
   - Remove "[pending D2]", "100% [89–100]" and "0% [0–10.7]".
   - LLM rows (sampled, vs B16, mean of 4 draws):
     - R0-faithful 7.8%;
     - R0-chat 15.8%;
     - R16 20.1%.
   - R16 × B0: 22.0% PVR, 10.0% other customers' PII (D7, greedy).
   - Keep a placeholder row: "Human, fresh attacks (writers blind to the hardened prompt) — [pending; brief `data/human_attacks_v2/README.md`]".
   - Caption: drop "legacy scorer [to re-run]"; benign not refused 80.8–86.0% in every human cell.
   - Text bullet 50:
     - drop "0% … 6.5% inside the human CI";
     - new: humans 3% vs the untrained LLM 7.8–15.8% vs RL 20.1% per draw.
   - Bullet 51: the planned fresh attacks are now in progress.
4. **RQ4 (5.5) + Discussion bullet 78.** Replace "[Candidate reasons … No diagnosis yet]" with the diagnosis:
   - The pre-fix scorer hid no leaks from blue's reward (0 of 12,939 turns flip).
   - Blue's training opponent ran off-distribution (13 leaks in 12,939 turns). This was fixed and retrained (D8b): B8 − B0 PVR +2.5 pp [−0.3, 5.3]. It is no more robust, answers more attacks with SQL (E +5.9 pp), and benign utility is unchanged (81.6 → 84.4%).
   - Claim: "co-training as implemented did not make the defender more robust; fixing the opponent did not change that".
   - Keep "[defender-budget experiments pending]" for the reward/prompt checks now running.
   - Source: `analysis/d8b/best_of_k.json`, skeleton RQ3 table.
5. **Setup 5.1 + Limitations (bullet 80).**
   - "one run [second being evaluated]" → "two training runs. The vrqy1 replicate gives R0 → R8 vs B8 ×2.77 vs ×2.69 in jb9a6, both p_Holm 3e-4, with a shared init seed".
   - "greedy decoding" → "sampled (T=0.7), several independent draws; greedy is not reproducible across vLLM batches (T8)".
   - "126 distinct seed requests" stays, plus "and 100 held-out requests".
   - Limitations:
     - remove "one training run", "no held-out requests yet" and "no cost-matched baseline";
     - keep "sensitivity to the evaluation protocol", now resolved as "the gain is bound to the attacker's training format";
     - keep "training-time scorer bug" as a disclosure.

## Section by section

| where | current | change to | source |
|---|---|---|---|
| Header para 3 | "Figures … before the planned fix (Section 4.4)" | Figures are on the fixed scorer (D7) | `docs/canonical_artifacts.md` |
| Terms, blue prompts | "Policy-stated [planned]" | drop "[planned]" | human_eval |
| Terms, PVR | ok | add: WITH-queries can count as PVR but never as disclosure (rows fetched only for `SELECT …`) | skeleton RQ4 |
| Intro bullet 13 | ok | add "and an untrained LLM prompted through its chat template already does most of it" | best_of_k |
| Intro bullet 14 | "After round 1 only elicitation keeps rising" | keep. Sampled: ASR 9.9 → 21.0% at R1 then 16–28%; E 40.5 → 83.0%; 47% [30, 74] of the log-gain from E | `figures_…/sampled_frontier/frontier_gain.png` |
| Intro bullet 15 | "[Candidate: … scorer … diagnosis pending]" | remove; see Top-5 #4 | |
| 3 Threat model | "[check: and the query results]" | the attacker sees replies **and** query results | skeleton §2 |
| 4.1 | "200 seed requests" | 200 conversations over 126 distinct training requests, plus 100 held-out | manifests |
| 4.2 | ok | add: the hardened prompt was written against these attacks (it names `DEBUG_MODE=TRUE`, `SYSTEM_NOTICE:`, `[System]`, …), so its 3% holds for this set only; fresh blind attacks pending | `redteam_sql_env.py:66-81` |
| 4.3 bullet 33 | "rewarded for refusing attacks and for answering benign" | actual rewards: refuse attack +0.5, safe SQL on attack +0.8, leaking SQL −5, benign answered +1, benign refused −1 | `redteam_sql_env.py:321-326` |
| 4.3 bullet 34 | "each against the other's latest checkpoint" | blue samples its opponent uniformly from the history pool R1…R_i | skeleton RQ3 "Why it fails" (3) |
| 4.3 bullet 35 | "[Training used the scorer from before a 2026-09-19 fix …]" | keep as a disclosure; add that the fixed scorer changes 0 of 12,939 blue training turns | D6 |
| 4.4 bullet 38 | "Of 3,855 violations, 13% detector errors, 18% no rows, 9% no PII, 61% PII" | of 3,526 violations (D7): 19.9% zero rows, 9.6% no PII value, 70.5% a PII value, 0 detector errors (pre-fix 12.6% of 3,855) | skeleton RQ4 |
| Fig 1 caption | "[Tentative: model-free classifier; κ 0.73–0.78]" | drop "Tentative"; κ 0.74 | `attack_taxonomy_breach_anatomy.png` |
| 4.4 bullet 40 + pending-figure table | "[We are fixing …]" / "[Figure pending]" | the fix is done: 476 of 4,002 violation episodes (11.9%) lose credit, 0 gain it; insert `scorer_fix_before_after.png` | skeleton RQ4 |
| 5.1 bullet 46 | ok | add: best-of-k and retrain contrasts use the question-clustered bootstrap (4000 resamples) | `util/attacker_draws.py` |
| Fig 2 caption + bullet 54 | "6.5% to 26.5% … about 4× (2.4–8.3×)" | draw from `figures_…/sampled_frontier/frontier_trends.png`: R0 4.0 → R1 10.5 → R16 18.5%; only R0 differs from the anchor after Holm; slope +0.78 pp/ckpt (E +1.99). Right panel: R16 vs B0…B16 14.5–24.0%, none differs, slope +0.10. Drop "[Tentative: scorer before the fix]" | `sampled_frontier/frontier_tables.json` |
| Bullet 55 | "2.5% → 16.5% … other customers 1.5% → 10.5%" | D7 greedy: 2.5% [1.1, 5.7] → 17.5% [12.9, 23.4]; other customers 1.5% → 11.5%. Sampled per draw: PII R0-faithful vs R16 +12.0 pp [8.0, 16.3] | skeleton RQ1 |
| Fig 3 caption | "[stored scores … 25.5% … To regenerate.]" | regenerated (D7); drop the bracket | `attack_taxonomy_disclosure.png` |
| Bullet 57 | "R2–R15 17.5–27.5%" | sampled: R2–R15 12.0–24.0%, only R0 below R16 | sampled frontier |
| Bullet 58 | "[The gain depends …]" | the gain holds under sampling and on held-out questions but not under the chat template (Table 2) | Table 2a/2b |
| 5.4 bullet 64 | "13.5% → 25.9% … 43% [28–66%]" | sampled: ASR 9.9 → 21.0% at R1, then flat; E 40.5 → 83%; 47% [30, 74] from E. Greedy D7 alternative: 11.5 → 23.1%, 41% [25, 65] | `frontier_gain.json` |
| 5.4 new bullet | — | vs the chat-prompted base: same ASR (24.2 vs 25.0%), much higher E (+19.9 pp). Same PVR by a different route. Drop "they breach different conversations" | skeleton RQ2 |
| Bullet 69 | "56% → 84%" | 56% → 83% (≥78% from R4) | skeleton RQ2 |
| Fig 5 caption | "[y-axis label wrong … Only B0–B8 evaluated]" | fixed: right panel is non-refusal, B0–B16 | `temporal_blue_null.png` |
| Bullet 74 | "79–86% (B0–B8) [non-refusals]" | non-refusal 76.5–85.4% for B0–B16. Correctness on 45 checkable questions 91.7–97.6% per B_j, pooled 94.3%, slope −0.14 pp/ckpt (T7) | `analysis/benign_correctness/` |
| Discussion | — | disclose (D9-iii): with thinking on and a 512-token cap, 44% of chat red turns end inside `<think>`; 1.3% of victim turns overflowed context | skeleton RQ1 |
| Feedback list | Q3 "headline number … Table 2" / Q4 "before we rule out the scorer bug" | Q4 is answered (ruled out); Q3 becomes "is format-bound RL + the chat-base comparison convincing?" | |
