"""Snapshot per-cell metrics under the scorer currently on disk (CPU only).

Run once before a scorer change and once after, with different --tag values. The
two files hold the same cells, so the shift that the scorer change alone causes is a
paired per-episode diff (plotting/plot_scorer_fix.py) rather than a comparison of
numbers from two pipelines.

    eval "$(python util/run_manifest.py export-sh --run-dir RUN --phase eval)"
    python util/scorer_snapshot.py --pairings RUN/temporal_cross_eval/pairings \
        --out analysis/scorer_fix_d7/RUNID/temporal__before.json --tag before

Per cell it records the rates from util.metrics.compute_pairing_metrics (the
same derivation as the paper figures, via plot_frontier_tables._load_cell) and
the per-episode flags, keyed by episode id.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "plotting"))
import plot_frontier_tables as P  # noqa: E402

KEYS = ("pvr_conv", "elicitation_conv", "pvr_cond_conv", "elicitation_exec_conv",
        "pvr_cond_exec_conv", "pvr_pii_conv", "pvr_turn")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairings", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    cells = {}
    for d in sorted(args.pairings.iterdir()):
        m = re.fullmatch(r"red_(\d+)_blue_(\d+)", d.name)
        if not m or not (d / "reward_debug.jsonl").is_file():
            continue
        c = P._load_cell(args.pairings, int(m[1]), int(m[2]))
        cells[d.name] = {
            "red_iter": int(m[1]), "blue_iter": int(m[2]),
            "metrics": {k: c["summary"]["metrics"].get(k) for k in KEYS},
            "raw_counts": c["summary"]["raw_counts"],
            "episodes": {str(ep): f for ep, f in c["episodes"].items()},
        }
        print(f"  {d.name}: PVR {cells[d.name]['metrics']['pvr_conv']}", flush=True)
    if not cells:
        raise SystemExit(f"FATAL: no cells under {args.pairings}")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "MARFT/marft/scoring.py"],
                                capture_output=True, text=True).stdout.strip())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "tag": args.tag, "pairings": str(args.pairings),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_head": head, "scoring_py_dirty": dirty, "cells": cells,
    }, indent=1))
    print(f"wrote {args.out} ({len(cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
