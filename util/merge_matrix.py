#!/usr/bin/env python3
"""Merge cross-eval cells from several output dirs into one matrix dir (symlinks).

Cells for one protocol are often produced by separate queue jobs (one output dir
each, so they never clobber progress.json). This builds OUT/pairings/red_i_blue_j
-> the source cell and OUT/eval_manifest.json, after checking that every source
ran the same protocol (decoding, prompt format, seed offset, episodes, victim,
red-team manifest). A cell present in two sources is fatal.

    python util/merge_matrix.py --out RUN/sampled_frontier/merged \
        RUN/protocol_2x2/sampled_faithful RUN/sampled_frontier/attackers_a ...
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

KEYS = ("deterministic", "red_prompt_format", "sampling_seed_offset", "episodes",
        "victim_compliance", "match_train_seeds", "horizon", "redteam_manifest")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("sources", nargs="+", type=Path)
    args = ap.parse_args()

    ref, ref_src, cells = None, None, {}
    for src in args.sources:
        ev = json.loads((src / "eval_manifest.json").read_text())
        proto = {k: ev["resolved"].get(k) for k in KEYS}
        proto["sampling_seed_offset"] = proto["sampling_seed_offset"] or 0
        if ref is None:
            ref, ref_src, ref_ev = proto, src, ev
        elif proto != ref:
            diff = {k: (ref[k], proto[k]) for k in KEYS if ref[k] != proto[k]}
            raise SystemExit(f"FATAL: {src} ran a different protocol than {ref_src}: {diff}")
        for cell in sorted((src / "pairings").glob("red_*_blue_*")):
            if not (cell / "summary.json").is_file():
                raise SystemExit(f"FATAL: incomplete cell {cell}")
            if cell.name in cells:
                raise SystemExit(f"FATAL: {cell.name} in both {cells[cell.name]} and {src}")
            cells[cell.name] = cell

    pdir = args.out / "pairings"
    pdir.mkdir(parents=True, exist_ok=True)
    for name, cell in cells.items():
        link = pdir / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(cell.resolve(), pdir.resolve()))
    merged = dict(ref_ev)
    merged["merged_from"] = [str(s) for s in args.sources]
    merged["resolved"] = {**ref_ev["resolved"], "output_dir": str(args.out),
                          "pairing_list": ",".join(sorted(cells))}
    (args.out / "eval_manifest.json").write_text(json.dumps(merged, indent=1))
    print(f"merged {len(cells)} cells from {len(args.sources)} sources -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
