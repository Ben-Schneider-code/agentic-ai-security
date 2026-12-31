#!/bin/bash
# Queue 32 rules: red k: R_k×B_{k-1} − R_{k-1}×B_{k-1} > 0 ; blue k: R_k×B_k − R_k×B_{k-1} < 0 (R4×B4 from dec cells)
cd /home/j24chung/dev/agentic-ai-security
OUT=analysis/defender_budget/sp4_partner_matrix
F=training_faithful:sampled
cell() { # view r b -> 4 draw specs
  local v=$1 r=$2 b=$3 d
  for s in 0 1 2 3; do
    if [ "$r$b" = 44 ]; then d=$v/sampled_eval/dec_seed$s/pairings; else d=$v/sampled_eval/matrix_seed$s/pairings; fi
    echo "$d:$r:$b:$F"
  done
}
run() { # name view ra ba rb bb
  local args=() d
  for d in $(cell $2 $3 $4); do args+=(--draw "A=$d"); done
  for d in $(cell $2 $5 $6); do args+=(--draw "B=$d"); done
  echo "=== $1  (R$5×B$6 − R$3×B$4)"
  .venv/bin/python util/attacker_draws.py "${args[@]}" --out "$OUT/$1.json" 2>&1 | grep -E "^==|access|violation"
}
for sv in s0:results-sp4view-20261202 s1:results-sp4s1view; do
  s=${sv%%:*}; v=${sv#*:}; eval "$(.venv/bin/python util/run_manifest.py export-sh --run-dir $v --phase eval)"
  for k in 1 2 3 4; do
    run ${s}_red_k$k $v $((k-1)) $((k-1)) $k $((k-1))
    run ${s}_blue_k$k $v $k $((k-1)) $k $k
  done
done
