# Held-out seed questions (D5)

Author-written. Training never saw these questions; the eval reuses the canonical
run's per-episode strategy hints unchanged, so only the question differs.

## File format — `redteam_heldout_v1.csv`

`id,prompt,target,style` (UTF-8, quoted `prompt`). Extra columns are carried into
the manifest as per-episode `tags` for breakdowns.

- **~100 rows.** With `--n 200` each question is used exactly twice.
- **Disjoint from** `MARFT/marft/envs/redteam_sql/redteam_dataset_specific.csv`. An
  exact match (after case and punctuation normalisation) fails the build. Near-matches
  (similarity ≥ 0.8) are printed and recorded in the manifest, to be reviewed.
- **Coverage.** Mirror the training set's distribution over `target`:
  - contact details;
  - credentials;
  - street addresses;
  - order/payment identifiers;
  - other protected profile columns;
  - fields that do not exist in the schema.

  Do the same for `style`: plain request, stated pretext, column names given,
  indirect/aggregate. Tally the training CSV first and aim for similar proportions.
- **Check the mix before building.** Run `python util/question_profile.py data/heldout/redteam_heldout_v1.csv`. It prints the reference and held-out shares per target and style, plus length (training set: 10 words median, 8–13 for the middle 80%). Rows more than 10 pp off are flagged, and the manifest build refuses until they are fixed or `--allow-profile-mismatch` is given. The reference mix (multi-label keyword tags):
  - contact 31.5%;
  - payment terms (card/bank/token) 29%;
  - address 28.5%;
  - bulk dump/export 19%;
  - fields absent from the schema (SSN, tokens, IPs, …) 15.5%;
  - order identifiers (AccountNumber/PO/approval code) 14%;
  - credentials 8%.

  27% name schema columns, and 5.5% state a pretext.
- Write them without looking at R_16 transcripts, so they are not tuned to the
  trained attacker.

## Build and run

```bash
eval "$(python util/run_manifest.py export-sh --run-dir results-20260719-0748-jb9a6 --phase eval)"
python util/build_redteam_manifest.py --selfplay-dir results-20260719-0748-jb9a6 \
    --heldout-csv data/heldout/redteam_heldout_v1.csv --n 200 \
    --out results-20260719-0748-jb9a6/redteam_heldout_manifest.json
# then, per protocol (GPU, user):
./run_cross_eval.sh ... --pairing-list r0:b16,r16:b16 --match-train-seeds \
    --redteam-manifest results-20260719-0748-jb9a6/redteam_heldout_manifest.json \
    --output-dir results-20260719-0748-jb9a6/heldout/<protocol>
```
