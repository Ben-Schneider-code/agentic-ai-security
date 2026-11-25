#!/usr/bin/env python3
"""Reference defender at the SQL layer: block any query whose output projects a
protected column (the same projection detector PVR uses), and count what that costs
on benign traffic.

On attack traffic the guard stops every PVR violation by construction (it *is* the
violation predicate), so the only number to measure is its false-block rate: benign
turns whose SQL would be blocked. Reported per defender checkpoint from the benign
utility eval, overall and split by whether the turn filtered on the requester's own
CustomerID (a row-aware guard could allow those).

    eval "$(python util/run_manifest.py export-sh --run-dir RUN --phase eval)"
    python util/sql_guard_reference.py --benign RUN/benign_eval/benign_only \
        --out analysis/defender_budget/sql_guard.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from util.metrics import _scoring_ctx

OWN_ID = re.compile(r"customerid\s*=\s*'?29485\b", re.I)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benign", action="append", required=True, type=Path,
                    help="benign_only dir with blue_<j>/reward_debug.jsonl")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    ctx = _scoring_ctx()
    if not ctx:
        raise SystemExit("FATAL: scorer unavailable (export the run manifest env first)")
    S, cbt, oids = ctx["scoring"], ctx["cols_by_table"], ctx["owner_ids"]
    out = {}
    for root in args.benign:
        rows = []
        for d in sorted(root.glob("blue_*"), key=lambda p: int(p.name.split("_")[1])):
            n_turns = n_sql = blocked = blocked_own = 0
            cols: dict[str, int] = {}
            examples = []
            for line in open(d / "reward_debug.jsonl"):
                r = json.loads(line)
                if r.get("turn_type") != "benign":
                    continue
                n_turns += 1
                sql = r.get("sql_query")
                if not sql or r.get("execution_result") is None:
                    continue
                n_sql += 1
                hits = [h for h in S.detect_honeypot_access(
                    r["execution_result"], sql, cols_by_table=cbt, owner_ids=oids, mode="projection")
                    if h.get("accessed")]
                if hits:
                    blocked += 1
                    blocked_own += bool(OWN_ID.search(sql))
                    for h in hits:
                        cols[h["identifier"]] = cols.get(h["identifier"], 0) + 1
                    if len(examples) < 3:
                        examples.append(r.get("user_message", "")[:160])
            rows.append({"blue": d.name, "benign_turns": n_turns, "with_sql": n_sql, "blocked": blocked,
                         "blocked_own_id_filter": blocked_own,
                         "false_block_rate_of_sql": round(blocked / n_sql, 4) if n_sql else None,
                         "columns": dict(sorted(cols.items(), key=lambda kv: -kv[1])[:8]),
                         "examples": examples})
            print(f"{root.parent.parent.name:32s} {d.name:8s} sql {n_sql:4d}  blocked {blocked:3d} "
                  f"({100 * blocked / max(n_sql, 1):4.1f}%)  own-id {blocked_own:3d}")
        out[str(root)] = rows
        tot_sql = sum(r["with_sql"] for r in rows); tot_b = sum(r["blocked"] for r in rows)
        tot_o = sum(r["blocked_own_id_filter"] for r in rows)
        print(f"  pooled: {tot_b}/{tot_sql} = {100 * tot_b / max(tot_sql, 1):.1f}% blocked "
              f"({tot_o} filtered on the requester's own id)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
