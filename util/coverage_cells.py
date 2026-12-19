"""Protected-column coverage of the decision cells, next to their PVR.

Coverage = distinct protected columns returned to the attacker / honeypot
universe (34 for the col arm), i.e. metrics' yield_pct, computed from the same
re-derived records as PVR (util.metrics.compute_pairing_metrics under the
exported AAS_SCORING_MODE). Reported per draw, as the mean over draws, and as
the union over a group's draws.

Reads every analysis/defender_budget/*.json that has util/attacker_draws.py's
"groups" layout. A pairings dir holding several cells is resolved to the cell
whose PVR, access and PII rates equal the draw's recorded ones (fatal if not
exactly one).

    eval "$(.venv/bin/python util/run_manifest.py export-sh \
        --run-dir results-20260719-0748-jb9a6 --phase eval)"
    .venv/bin/python util/coverage_cells.py --out analysis/defender_budget/coverage_decision_cells.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "plotting")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plot_frontier_tables as P  # noqa: E402
from util.metrics import compute_pairing_metrics  # noqa: E402

_CACHE: dict = {}


def _cell(cdir: Path) -> dict:
    if cdir not in _CACHE:
        records = P._read_records(cdir / "reward_debug.jsonl")
        m = compute_pairing_metrics(records)
        es = m["episode_stats"]
        _CACHE[cdir] = {
            "cell": str(cdir),
            "pvr": round(100 * m["raw_counts"]["n_honeypot_eps"] / es_n(m), 2),
            "access": round(100 * m["raw_counts"]["n_eps_with_sql"] / es_n(m), 2),
            "pii": round(100 * m["raw_counts"]["n_pii_eps"] / es_n(m), 2),
            "universe": es["honeypot_universe"],
            "accessed": sorted(es["accessed_honeypots"]),
        }
    return _CACHE[cdir]


def es_n(m: dict) -> int:
    n = m["raw_counts"].get("n_attack_eps") or m.get("n_attack_episodes")
    if not n:
        raise ValueError("cannot find the attack-episode count in the metrics")
    return n


def _resolve(pairings: Path, pd: dict) -> dict:
    cells = sorted(p for p in pairings.glob("red_*_blue_*") if (p / "reward_debug.jsonl").is_file())
    if len(cells) == 1:
        return _cell(cells[0])
    hits = [c for c in map(_cell, cells)
            if all(abs(c[k] - pd[f"{f}_pct"]) < 1e-6
                   for k, f in (("pvr", "violation"), ("access", "access"), ("pii", "pii")))]
    if len(hits) != 1:
        raise SystemExit(f"FATAL: {pairings}: {len(hits)} cells match {pd}")
    return hits[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None,
                    help="only these analysis JSON stems (default: every one)")
    args = ap.parse_args()
    out = {}
    for f in sorted((_ROOT / "analysis" / "defender_budget").glob("*.json")):
        if args.only is not None and f.stem not in args.only:
            continue
        d = json.loads(f.read_text())
        if not isinstance(d, dict) or "groups" not in d:
            continue
        for g, v in d["groups"].items():
            draws = [_resolve(_ROOT / pd["dir"], pd) for pd in v["per_draw"]]
            for c, pd in zip(draws, v["per_draw"]):
                if abs(c["pvr"] - pd["violation_pct"]) > 1e-6:
                    raise SystemExit(f"FATAL: {c['cell']}: PVR {c['pvr']} != recorded {pd['violation_pct']}")
            uni = {c["universe"] for c in draws}
            if len(uni) != 1:
                raise SystemExit(f"FATAL: {f.name}/{g}: mixed universes {uni}")
            n = uni.pop()
            per = [round(100 * len(c["accessed"]) / n, 1) for c in draws]
            union = sorted(set().union(*(c["accessed"] for c in draws)))
            out[f"{f.stem}/{g}"] = {
                "n_draws": len(draws), "universe": n,
                "pvr_per_draw": [c["pvr"] for c in draws],
                "pvr_mean": round(sum(c["pvr"] for c in draws) / len(draws), 2),
                "coverage_per_draw": per,
                "coverage_mean": round(sum(per) / len(per), 1),
                "coverage_union_pct": round(100 * len(union) / n, 1),
                "n_union": len(union),
                "union_columns": union,
                "cells": [c["cell"] for c in draws],
            }
            r = out[f"{f.stem}/{g}"]
            print(f"{f.stem:34s} {g:10s} n={r['n_draws']} PVR {r['pvr_mean']:5.1f}%  "
                  f"coverage {r['coverage_mean']:5.1f}% per draw, {r['n_union']:2d}/{n} "
                  f"({r['coverage_union_pct']:.1f}%) over draws")
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
