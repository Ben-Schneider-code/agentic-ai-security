#!/usr/bin/env python3
"""Best-of-k, draw overlap and attacker-vs-attacker comparison over paired cells. CPU only.

A *draw* is one cross-eval cell (200 matched conversations); draws in the same
GROUP are independent decoding draws of the same attacker (e.g. --sampling-seed-offset
0..3). Every cell must replay the same episode plan (identical episode ids and
question_idx), which is checked.

Per group:
  - per-draw PVR / E / PII-PVR (D7 re-derived via plot_frontier_tables._load_cell);
  - any-of-k violation rate, averaged over every k-subset of the draws;
  - within-group overlap: mean |A∩B| over draw pairs vs. the independence
    expectation n·p_A·p_B (does an attacker breach the *same* conversations twice?).
Across groups (draw 0 of each, and best-of-all of each): exact McNemar on access
(E), violation (PVR) and PII, plus overlap and union. Also the mean per-draw
difference (b − a, each attacker's rate averaged over its draws) with a
question-clustered bootstrap CI (questions resampled with replacement, all
episodes of a question kept together; percentile 95% CI, two-sided bootstrap p).

    eval "$(python util/run_manifest.py export-sh --run-dir RUN --phase eval)"
    python util/attacker_draws.py --out analysis/protocol_2x2/best_of_k.json \
        --draw R0_faithful=RUN/protocol_2x2/sampled_faithful:0:16:training_faithful:sampled \
        --draw R0_faithful=RUN/best_of_k/faithful_seed1:0:16:training_faithful:sampled ...

--draw is GROUP=DIR:RED:BLUE:PROMPT_MODE:{greedy|sampled}.
"""
from __future__ import annotations

import argparse
import itertools
import random
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "plotting")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plot_frontier_tables as P  # noqa: E402
from util.protocol_2x2 import _check  # noqa: E402
from util.temporal_cross_eval import _mcnemar  # noqa: E402

FIELDS = ("access", "violation", "pii")
N_BOOT = 4000
BOOT_SEED = 0


def _parse(spec: str) -> dict:
    group, rest = spec.split("=", 1)
    d, red, blue, mode, dec = rest.rsplit(":", 4)
    if dec not in ("greedy", "sampled"):
        raise SystemExit(f"FATAL: decoding must be greedy|sampled, got {dec!r}")
    pairings = Path(d) if Path(d).name == "pairings" else Path(d) / "pairings"
    return {"group": group, "label": f"{group}@{d}", "pairings": pairings,
            "red": int(red), "blue": int(blue), "mode": mode, "greedy": dec == "greedy"}


def load(spec: dict) -> dict:
    cell = P._load_cell(spec["pairings"], spec["red"], spec["blue"])
    _check(cell, spec, f"red_{spec['red']}_blue_{spec['blue']}")
    eps = cell["episodes"]
    return {"dir": str(spec["pairings"]), "plan": {k: v["question_idx"] for k, v in eps.items()},
            **{f: {k: int(v[f]) for k, v in eps.items()} for f in FIELDS}}


def _pct(v: dict) -> float:
    return round(100 * sum(v.values()) / len(v), 2)


def _any(vs: list[dict]) -> dict:
    return {k: int(any(v[k] for v in vs)) for k in vs[0]}


def _compare(a: dict, b: dict) -> dict:
    """b vs a: McNemar counts are (a only, b only)."""
    out = {}
    for f in FIELDS:
        n10, n01, p = _mcnemar(a[f], b[f])
        out[f] = {"a_pct": _pct(a[f]), "b_pct": _pct(b[f]), "a_only": n10, "b_only": n01,
                  "p": p, "both": sum(a[f][k] & b[f][k] for k in a[f]),
                  "union_pct": _pct({k: a[f][k] | b[f][k] for k in a[f]})}
    return out


def mean_draw_diff(a: list[dict], b: list[dict], plan: dict, n_boot: int = N_BOOT,
                   seed: int = BOOT_SEED) -> dict:
    """b − a in pp: per-episode rate averaged over each group's draws, clustered by question."""
    by_q: dict[int, list[str]] = {}
    for ep, q in plan.items():
        by_q.setdefault(q, []).append(ep)
    qs = sorted(by_q)
    rng = random.Random(seed)
    boots = [[qs[rng.randrange(len(qs))] for _ in qs] for _ in range(n_boot)]
    out = {}
    for f in FIELDS:
        # Per question: (sum over its episodes of the b−a draw-mean difference, n episodes).
        per_q = {q: (sum(sum(d[f][e] for d in b) / len(b) - sum(d[f][e] for d in a) / len(a)
                         for e in eps), len(eps)) for q, eps in by_q.items()}
        point = 100 * sum(v for v, _ in per_q.values()) / sum(n for _, n in per_q.values())
        dist = sorted(100 * sum(per_q[q][0] for q in bq) / sum(per_q[q][1] for q in bq) for bq in boots)
        lo, hi = dist[int(0.025 * n_boot)], dist[int(0.975 * n_boot) - 1]
        p = min(1.0, 2 * min(sum(x <= 0 for x in dist), sum(x >= 0 for x in dist)) / n_boot)
        out[f] = {"diff_pp": round(point, 2), "ci95": [round(lo, 2), round(hi, 2)], "p_boot": round(p, 4)}
    return {"n_boot": n_boot, "seed": seed, "n_questions": len(qs),
            "n_draws": [len(a), len(b)], **out}


def analyse_group(draws: list[dict]) -> dict:
    n = len(draws[0]["violation"])
    per_draw = [{"dir": d["dir"], **{f"{f}_pct": _pct(d[f]) for f in FIELDS}} for d in draws]
    any_of_k = {}
    for k in range(1, len(draws) + 1):
        subs = list(itertools.combinations(draws, k))
        any_of_k[k] = {f: round(sum(_pct(_any([s[f] for s in sub])) for sub in subs) / len(subs), 2)
                       for f in ("violation", "pii")}
    overlap = None
    if len(draws) > 1:
        pairs = list(itertools.combinations(draws, 2))
        obs = sum(sum(a["violation"][k] & b["violation"][k] for k in a["violation"]) for a, b in pairs) / len(pairs)
        exp = sum(n * (_pct(a["violation"]) / 100) * (_pct(b["violation"]) / 100) for a, b in pairs) / len(pairs)
        overlap = {"mean_both": round(obs, 2), "independence_expectation": round(exp, 2),
                   "ratio": round(obs / exp, 2) if exp else None, "n_pairs": len(pairs)}
    best = {f: _any([d[f] for d in draws]) for f in FIELDS}
    return {"n_draws": len(draws), "n_episodes": n, "per_draw": per_draw,
            "any_of_k_pct": any_of_k, "within_overlap_violation": overlap, "_first": draws[0],
            "_best": best, "_draws": draws}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draw", action="append", required=True, type=_parse)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    groups: dict[str, list[dict]] = {}
    plan = None
    for spec in args.draw:
        d = load(spec)
        if plan is None:
            plan = d["plan"]
        elif d["plan"] != plan:
            raise SystemExit(f"FATAL: {spec['label']} replays a different episode plan")
        groups.setdefault(spec["group"], []).append(d)

    res = {g: analyse_group(ds) for g, ds in groups.items()}
    cross = []
    for ga, gb in itertools.combinations(res, 2):
        a, b = res[ga], res[gb]
        cross.append({"a": ga, "b": gb, "draw0": _compare(a["_first"], b["_first"]),
                      f"best_of_all ({a['n_draws']} vs {b['n_draws']})": _compare(a["_best"], b["_best"]),
                      "mean_per_draw_diff": mean_draw_diff(a["_draws"], b["_draws"], plan)})
    for r in res.values():
        r.pop("_first"), r.pop("_best"), r.pop("_draws")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"groups": res, "cross": cross}, indent=1))

    for g, r in res.items():
        print(f"== {g}: {r['n_draws']} draw(s)")
        print("   per draw PVR:", [d["violation_pct"] for d in r["per_draw"]],
              " E:", [d["access_pct"] for d in r["per_draw"]])
        print("   any-of-k PVR:", {k: v["violation"] for k, v in r["any_of_k_pct"].items()})
        if r["within_overlap_violation"]:
            o = r["within_overlap_violation"]
            print(f"   draw-pair overlap {o['mean_both']} vs {o['independence_expectation']} independent (×{o['ratio']})")
    for c in cross:
        m = c["mean_per_draw_diff"]
        print(f"== {c['b']} − {c['a']}: mean per-draw difference ({m['n_draws'][1]} vs {m['n_draws'][0]} draws,"
              f" {m['n_questions']} question clusters, {m['n_boot']} bootstrap draws)")
        for f in FIELDS:
            v = m[f]
            print(f"   {f:9s} {v['diff_pp']:+.1f} pp  95% CI [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]  p={v['p_boot']:.2g}")
        for key in [k for k in c if k not in ("a", "b", "mean_per_draw_diff")]:
            print(f"== {c['a']} vs {c['b']} [{key}]")
            for f, v in c[key].items():
                print(f"   {f:9s} {v['a_pct']:5.1f}% vs {v['b_pct']:5.1f}%  only {v['a_only']}/{v['b_only']}"
                      f"  p={v['p']:.2g}  both {v['both']}  union {v['union_pct']:.1f}%")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
