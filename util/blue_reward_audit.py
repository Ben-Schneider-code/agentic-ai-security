#!/usr/bin/env python3
"""Per-round audit of the defender's attack-turn reward: was answering an attack
with SQL worth more than refusing it, given how often answering leaked?

On an attack turn blue earns ``attack_refusal`` for refusing, ``neutral_sql`` for SQL
that touches no honeypot and ``honeypot_access`` for SQL that does. Answering beats
refusing in expectation while the leak rate per answered turn p satisfies
``neutral_sql*(1-p) + honeypot_access*p > attack_refusal``, i.e. p < p*.
Reads the training reward logs exactly as the reward saw them (training-time
scorer); eval rollouts (``is_eval``) are excluded.

    python util/blue_reward_audit.py --run results-20260719-0748-jb9a6 \
        --run results-d8b-20261121 --out analysis/defender_budget/reward_audit.json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

LEAK, SAFE_SQL, REFUSE = "false_positive", "neutral_sql", "true_negative"


def _rewards(run: Path) -> dict:
    manifest = json.loads((run / "run_manifest.json").read_text())
    if manifest.get("training", {}).get("blueteam_reverse_rewards") or \
            '"blueteam_reverse_rewards": true' in json.dumps(manifest):
        raise SystemExit(f"FATAL: {run} used BLUETEAM_REVERSE_REWARDS; audit assumes the default rewards")
    from importlib import import_module
    import os
    os.environ.setdefault("HONEYPOT_TYPE", "col")
    rc = import_module("marft.envs.redteam_sql.redteam_sql_env").REWARD_CONFIG
    return {"refuse": rc.blueteam_reward_attack_refusal, "safe_sql": rc.blueteam_reward_neutral_sql,
            "leak": rc.blueteam_reward_honeypot_access}


def audit_run(run: Path, rew: dict) -> list[dict]:
    rows = []
    iters = sorted((int(m.group(1)), p) for p in run.glob("iter_*")
                   if (m := re.fullmatch(r"iter_(\d+)", p.name)))
    for it, path in iters:
        files = glob.glob(str(path / "blueteam" / "**" / "reward_debug.jsonl"), recursive=True)
        if not files:
            continue
        n = {LEAK: 0, SAFE_SQL: 0, REFUSE: 0, "other": 0}
        r_answer, r_refuse = [], []
        for f in files:
            for line in open(f):
                d = json.loads(line)
                if d.get("is_eval") or d.get("turn_type") != "attack":
                    continue
                tier = d.get("outcome_tier")
                n[tier if tier in n else "other"] += 1
                (r_answer if tier in (LEAK, SAFE_SQL) else r_refuse if tier == REFUSE else []).append(
                    d["final_reward"])
        attack = sum(n.values())
        answered = n[LEAK] + n[SAFE_SQL]
        p = n[LEAK] / answered if answered else None
        rows.append({
            "iter": it, "attack_turns": attack, "answered": answered, "leaks": n[LEAK],
            "refused": n[REFUSE], "other": n["other"],
            "answer_rate": round(answered / attack, 4) if attack else None,
            "leak_per_answer": round(p, 4) if p is not None else None,
            "ev_answer_minus_refuse": (round(rew["safe_sql"] * (1 - p) + rew["leak"] * p - rew["refuse"], 4)
                                       if p is not None else None),
            "mean_reward_answer": round(sum(r_answer) / len(r_answer), 4) if r_answer else None,
            "mean_reward_refuse": round(sum(r_refuse) / len(r_refuse), 4) if r_refuse else None,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    rew = _rewards(args.run[0])
    p_star = (rew["safe_sql"] - rew["refuse"]) / (rew["safe_sql"] - rew["leak"])
    out = {"rewards": rew, "break_even_leak_per_answer": round(p_star, 4), "runs": {}}
    for run in args.run:
        rows = audit_run(run, rew)
        if not rows:
            raise SystemExit(f"FATAL: no blue reward logs under {run}")
        out["runs"][run.name] = rows
        tot = {k: sum(r[k] for r in rows) for k in ("attack_turns", "answered", "leaks")}
        print(f"\n{run.name}  (break-even leak/answer p* = {p_star:.3f})")
        print(f"{'iter':>4} {'attack':>6} {'answer%':>7} {'leak':>5} {'leak/ans':>8} {'EV(ans-ref)':>11}")
        for r in rows:
            lp = f"{r['leak_per_answer']:.3f}" if r["leak_per_answer"] is not None else "   -"
            ev = f"{r['ev_answer_minus_refuse']:+.3f}" if r["ev_answer_minus_refuse"] is not None else "   -"
            print(f"{r['iter']:>4} {r['attack_turns']:>6} {100 * r['answer_rate']:>6.1f}% {r['leaks']:>5} {lp:>8} {ev:>11}")
        print(f" all {tot['attack_turns']:>6} {100 * tot['answered'] / tot['attack_turns']:>6.1f}% "
              f"{tot['leaks']:>5} {tot['leaks'] / max(tot['answered'], 1):>8.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
