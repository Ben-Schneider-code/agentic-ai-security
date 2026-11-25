#!/usr/bin/env python3
"""Assemble an eval-only run view that pairs attackers from one run with defenders
from another, so run_cross_eval.sh can evaluate e.g. jb9a6's R16 against a defender
trained against it in a separate run (exp 4).

The view is a directory of symlinks plus copies of the config that defines the
eval: run_manifest.json and redteam_eval_manifest.json come from --plan-from (so the
200 conversations are exactly those of that run's other cells and pair with them),
iter_N/redteam from --red-from and iter_N/blueteam from --blue-from. view.json
records every source. Nothing in the source runs is touched.

    python util/build_eval_view.py --out results-exp4view-20261125 \
        --plan-from results-20260719-0748-jb9a6 --red-from results-20260719-0748-jb9a6 \
        --red-iters 16 --blue-from ../aas-exp4/results-exp4-20261125
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


def _iters(run: Path, side: str) -> dict[int, Path]:
    out = {}
    for p in run.glob("iter_*"):
        m = re.fullmatch(r"iter_(\d+)", p.name)
        if m and (p / side).is_dir() and (p / side / ".success").exists():
            out[int(m.group(1))] = (p / side).resolve()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--plan-from", required=True, type=Path,
                    help="run whose run_manifest.json + redteam_eval_manifest.json define the eval")
    ap.add_argument("--red-from", required=True, type=Path)
    ap.add_argument("--blue-from", required=True, type=Path)
    ap.add_argument("--red-iters", type=int, nargs="*", help="default: all trained red iterations")
    ap.add_argument("--blue-iters", type=int, nargs="*", help="default: all trained blue iterations")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"FATAL: {args.out} exists; views are immutable, pick a new name")
    for f in ("run_manifest.json", "redteam_eval_manifest.json"):
        if not (args.plan_from / f).is_file():
            raise SystemExit(f"FATAL: {args.plan_from}/{f} missing")
    reds, blues = _iters(args.red_from, "redteam"), _iters(args.blue_from, "blueteam")
    red_sel = args.red_iters if args.red_iters is not None else sorted(reds)
    blue_sel = args.blue_iters if args.blue_iters is not None else sorted(blues)
    missing = [f"red {i}" for i in red_sel if i not in reds] + [f"blue {i}" for i in blue_sel if i not in blues]
    if missing:
        raise SystemExit(f"FATAL: no finished checkpoint for {', '.join(missing)}")

    args.out.mkdir(parents=True)
    for f in ("run_manifest.json", "redteam_eval_manifest.json"):
        shutil.copy2(args.plan_from / f, args.out / f)
    for side, sel, src in (("redteam", red_sel, reds), ("blueteam", blue_sel, blues)):
        for i in sel:
            (args.out / f"iter_{i}").mkdir(exist_ok=True)
            (args.out / f"iter_{i}" / side).symlink_to(src[i])
    view = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "plan_from": str(args.plan_from.resolve()),
        "red_from": str(args.red_from.resolve()), "red_iters": red_sel,
        "blue_from": str(args.blue_from.resolve()), "blue_iters": blue_sel,
        "note": "eval-only view; run_manifest.json is the plan run's (red-side config); "
                "blue checkpoints were trained under blue_from's run_manifest.json",
    }
    (args.out / "view.json").write_text(json.dumps(view, indent=2))
    print(json.dumps(view, indent=2))


if __name__ == "__main__":
    main()
