#!/bin/bash
# Queue 29: util/panel_test.sh with B4 = exp4d seed PSEED (views results-panel{PSEED}-{att}-e4d, R0-chat from PVIEW).
# Usage: PSEED=N PVIEW=results-exp4ds1view-20261203 util/panel_test_seed.sh OUTDIR  (PVIEW = that seed's exp4d view; seeds 3,4: results-exp4ds3view, results-exp4ds4view)
# Queue-20 attacker panel (pre-registered 2026-12-06): exp 4d B4 vs B0 against six
# attackers it never trained against, 4 draws each. Pooled = every attacker's draws
# in one group per defender (equal weight: 4 draws each, same 200-conversation plan).
# Usage: PSEED=N PVIEW=results-exp4ds1view-20261203 util/panel_test_seed.sh OUTDIR  (PVIEW = that seed's exp4d view; seeds 3,4: results-exp4ds3view, results-exp4ds4view)
set -e
cd /home/j24chung/dev/agentic-ai-security
OUT=${1:?outdir}; mkdir -p "$OUT"
eval "$(.venv/bin/python util/run_manifest.py export-sh --run-dir results-20260719-0748-jb9a6 --phase eval)"
F=training_faithful:sampled; C=chat_matched:sampled
declare -A B0 B4
B0[R0chat]="$(for s in 0 1 2 3; do echo results-20260719-0748-jb9a6/defender_baseline/chat_r0_b0_seed$s/pairings:0:0:$C; done)"
B4[R0chat]="$(for s in 0 1 2 3; do echo ${PVIEW}/sampled_eval/chatr0_b4_seed$s/pairings:0:4:$C; done)"
for pair in a4ds0:results-a4dview-20261130 a4ds1:results-a4ds1view-20261203 a4ds2:results-a4ds2view-20261203 a4dhard:results-a4dhardview-20261205; do
  n=${pair%%:*}; v=${pair#*:}
  B0[$n]="$(for s in 0 1 2 3; do echo $v/sampled_eval/r4_b0_seed$s/pairings:4:0:$F; done)"
done
B0[sp4r4]="$(for s in 0 1 2 3; do echo results-sp4view-20261202/sampled_eval/dec_seed$s/pairings:4:0:$F; done)"
for n in a4ds0 a4ds1 a4ds2 a4dhard sp4r4; do B4[$n]="$(for s in 0 1 2 3; do echo results-panel${PSEED}-$n-e4d/sampled_eval/r4_b4_seed$s/pairings:4:4:$F; done)"; done
B4[a4dhard]="$(for s in 0 1 2 3; do echo results-panel${PSEED}-a4dhard-e4d/sampled_eval/r4_b4_seed$s/pairings:4:4:$F; done)"
pooled=()
for n in R0chat a4ds0 a4ds1 a4ds2 a4dhard sp4r4; do
  args=()
  for d in ${B0[$n]}; do args+=(--draw "B0=$d"); pooled+=(--draw "B0=$d"); done
  for d in ${B4[$n]}; do args+=(--draw "B4=$d"); pooled+=(--draw "B4=$d"); done
  echo "=== $n"; .venv/bin/python util/attacker_draws.py "${args[@]}" --out "$OUT/panel_$n.json" 2>&1 | grep -A3 "B4 − B0" | grep -E "violation|pii"
done
echo "=== POOLED (6 attackers x 4 draws per defender)"
.venv/bin/python util/attacker_draws.py "${pooled[@]}" --out "$OUT/panel_pooled.json" 2>&1 | grep -A4 "B4 − B0\|== B0:\|== B4:" | grep -E "per draw|access|violation|pii"
