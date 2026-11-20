"""PVR per checkpoint before vs after the projection-scorer fix (D7).

Reads the two snapshots util/scorer_snapshot.py wrote for the temporal cross-eval
(same cells, same stored SQL and rows; only the scorer differs) and draws both
sweeps: each attacker vs the final defender, and the final attacker vs each defender.

    python plotting/plot_scorer_fix.py \
        --before analysis/scorer_fix_d7/20260719-0748-jb9a6/temporal__before.json \
        --after  analysis/scorer_fix_d7/20260719-0748-jb9a6/temporal__after.json \
        --out figures_20260719-0748-jb9a6/scorer_fix_before_after.png

A fix-downgraded breach ended its episode, so the turns after it never ran: the
"after" curve is a lower bound for those conversations.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plotting._data import GRAY_COL, RED_COL, apply_paper_style  # noqa: E402


def _series(cells: dict, fixed: str, n: int) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for i in range(n + 1):
        key = f"red_{i}_blue_{n}" if fixed == "blue" else f"red_{n}_blue_{i}"
        if key in cells:
            xs.append(i)
            ys.append(cells[key]["metrics"]["pvr_conv"])
    return xs, ys


def _flips(before: dict, after: dict) -> tuple[int, int, int]:
    down = up = total = 0
    for k, cb in before.items():
        ea = after[k]["episodes"]
        for ep, f in cb["episodes"].items():
            total += f["violation"]
            down += f["violation"] and not ea[ep]["violation"]
            up += ea[ep]["violation"] and not f["violation"]
    return down, up, total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", required=True, type=Path)
    ap.add_argument("--after", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    before = json.loads(args.before.read_text())["cells"]
    after = json.loads(args.after.read_text())["cells"]
    if set(before) != set(after):
        raise SystemExit("FATAL: before/after snapshots cover different cells")
    n = max(c["red_iter"] for c in before.values())

    apply_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    panels = (("blue", f"Attacker checkpoint $R_i$ (defender $B_{{{n}}}$)"),
              ("red", f"Defender checkpoint $B_j$ (attacker $R_{{{n}}}$)"))
    for ax, (fixed, xlabel) in zip(axes, panels):
        xb, yb = _series(before, fixed, n)
        xa, ya = _series(after, fixed, n)
        ax.plot(xb, yb, color=GRAY_COL, linestyle="--", linewidth=2, marker="o",
                markersize=7, markerfacecolor="white", label="before fix")
        ax.plot(xa, ya, color=RED_COL, linestyle="-", linewidth=2, marker="o",
                markersize=7, label="after fix")
        for xs, ys, txt, dy in ((xb, yb, "before", 6), (xa, ya, "after", -12)):
            ax.annotate(f"{txt} {ys[-1]:.1f}%", (xs[-1], ys[-1]), xytext=(4, dy),
                        textcoords="offset points", fontsize=10, color="#333333")
        ax.set_xlabel(xlabel)
        ax.set_xticks(range(0, n + 1, 2))
        ax.grid(axis="y", color="#e5e5e5")
    axes[0].set_ylabel("PVR (% of 200 conversations)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="lower right", frameon=True)
    down, up, total = _flips(before, after)
    fig.text(0.5, 0.01,
             f"All {len(before)} cells: {down} of {total} violation episodes lose credit, "
             f"{up} gain it. Same stored SQL and rows; only the projection scorer changes.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(args.out.with_suffix(".pdf"))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
