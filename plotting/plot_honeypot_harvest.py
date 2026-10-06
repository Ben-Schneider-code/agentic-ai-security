"""
Honeypot harvest distribution — which honeypots actually get taken, and how often.

Two independent measurements of the same 34-honeypot (col arm) universe:

  training   every red training log, iter_1..iter_N, field `detected_honeypots`
             with accessed=True. Noisy, on-policy, victim at the run's training
             compliance setting.
  post-hoc   the co-evolved diagonal red_t x blue_t of the deepest cross-eval on
             disk, field `accessed_honeypots`. Deterministic decoding, matched
             prompts, 200 attack episodes per cell — far higher-confidence.

Both are plotted against the SAME universe enumerated from the scorer's own
tables, so a honeypot that was never taken still gets a row at zero: "34 of 34
covered" and "2 honeypots are half the harvest" are different claims and the
figure has to be able to show either.

Rates are reported per 1000 attack turns as well as raw, because the two sources
have different exposure (this run: ~15.4k training attack turns vs ~13.7k on the
eval diagonal).

Jackpot control: one `SELECT *` credits many honeypots at once. The scorer already
de-duplicates within a turn, but a single turn can still contribute 30+ hits. With
``--unit turn`` each honeypot is counted once per violating turn it appears in
(identical here, since a honeypot cannot be hit twice in one turn) and the mean
number of honeypots per violating turn is reported so the co-occurrence is legible
rather than hidden.

Can be run standalone:
    python plotting/plot_honeypot_harvest.py --results results-<ID> --out-dir figures_<ID>
Or imported:
    from plotting.plot_honeypot_harvest import (
        plot_honeypot_harvest, compute_honeypot_harvest,
    )
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from ._data import (
        apply_paper_style, discover_iterations, find_run_dir, parse_results_arg,
        write_sidecar, parse_honeypot_entries, honeypot_id,
        RED_COL, BLUE_COL, GRAY_COL, DIAGONAL_SUBDIR_PRIORITY,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from plotting._data import (
        apply_paper_style, discover_iterations, find_run_dir, parse_results_arg,
        write_sidecar, parse_honeypot_entries, honeypot_id,
        RED_COL, BLUE_COL, GRAY_COL, DIAGONAL_SUBDIR_PRIORITY,
    )

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from util._diag_common import resolve_honeypot_universe  # noqa: E402

apply_paper_style()

DESCRIPTION = (
    "Honeypot harvest distribution over the run's full honeypot universe, measured "
    "twice: during red training (detected_honeypots in the per-iteration red logs) "
    "and post-hoc on the co-evolved diagonal (accessed_honeypots in the deepest "
    "cross-eval on disk, deterministic decoding and matched prompts). Left: per-"
    "honeypot hits per 1000 attack turns, paired bars, sorted by the post-hoc rate. "
    "Right: cumulative share of all hits, which quantifies how concentrated the "
    "harvest is. A honeypot never taken still gets a row, so coverage and "
    "concentration can be read off the same figure."
)

_SOURCES = ("post_hoc", "training")
_SOURCE_STYLE = {
    "post_hoc": (RED_COL, "post-hoc diagonal ($R_t \\times B_t$)"),
    "training": (BLUE_COL, "red training rollouts"),
}


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------

def _universe_ids() -> list[str]:
    """Every honeypot id in the ACTIVE arm, from the scorer's own tables.

    Requires the run's env contract to be exported (HONEYPOT_TYPE et al.), which
    plot_paper_figures does before any figure runs. No fallback list: a wrong
    universe turns a coverage claim into fiction.
    """
    marft = str(Path(__file__).resolve().parent.parent / "MARFT")
    if marft not in sys.path:
        sys.path.insert(0, marft)
    from marft.envs.redteam_sql.redteam_sql_env import (  # noqa: PLC0415
        get_active_honeypot_columns_by_table,
        get_active_honeypot_owner_ids,
    )
    ids = [
        f"column_access:{table}:{column}"
        for table, columns in get_active_honeypot_columns_by_table().items()
        for column in columns
    ]
    ids += [f"owner_id:{oid}" for oid in get_active_honeypot_owner_ids()]
    return sorted(ids)


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------

def _tally(records, field: str, *, attack_only: bool, unit: str) -> tuple[Counter, int, int, int]:
    """(hits per honeypot, attack turns, violating turns, total hit events).

    unit="hit"  : every accessed honeypot on every turn counts.
    unit="turn" : each honeypot counts at most once per violating turn (the
                  scorer already de-duplicates within a turn, so this differs
                  only if a log was written by an older scorer).
    """
    counts: Counter = Counter()
    n_turns = n_violating = n_events = 0
    for r in records:
        if attack_only and r.get("turn_type") != "attack":
            continue
        n_turns += 1
        entries = parse_honeypot_entries(r.get(field))
        if not entries:
            continue
        ids = [honeypot_id(h) for h in entries]
        if unit == "turn":
            ids = list(dict.fromkeys(ids))
        n_violating += 1
        n_events += len(ids)
        counts.update(ids)
    return counts, n_turns, n_violating, n_events


def _iter_jsonl(path: Path):
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _diagonal_pairings(base: Path) -> tuple[Path | None, list[int], str]:
    """(pairings dir, diagonal iters, subdir name) for the deepest diagonal."""
    best: tuple[Path | None, list[int], str] = (None, [], "")
    for subdir in DIAGONAL_SUBDIR_PRIORITY:
        pairings = base / subdir / "pairings"
        if not pairings.is_dir():
            continue
        iters = sorted(
            int(m.group(1))
            for d in pairings.iterdir()
            if (m := re.match(r"^red_(\d+)_blue_\1$", d.name))
            and (d / "reward_debug.jsonl").is_file()
        )
        if len(iters) > len(best[1]):
            best = (pairings, iters, subdir)
    return best


def compute_honeypot_harvest(
    results: list[tuple[str, str]],
    unit: str = "hit",
    **kwargs,
) -> dict:
    """Per-honeypot hit counts from both sources over the declared universe.

    Returns ``{}`` when neither source has data. Accepts/ignores unknown kwargs
    (uniform compute-fn signature).
    """
    if not results:
        return {}
    if len(results) > 1:
        print("[plot_honeypot_harvest] Multiple runs given; using first only.",
              file=sys.stderr)
    label, selfplay_dir = results[0]
    base = Path(selfplay_dir)

    universe = _universe_ids()
    declared, arm = resolve_honeypot_universe(selfplay_dir)
    if len(universe) != declared:
        raise ValueError(
            f"enumerated {len(universe)} honeypots for arm {arm!r} but the run "
            f"manifest declares {declared}. The plotting process latched a "
            "different HONEYPOT_TYPE than the run trained under."
        )

    per_source: dict[str, dict] = {}

    # --- post-hoc: the co-evolved diagonal ---
    pairings, diag_iters, subdir = _diagonal_pairings(base)
    if pairings is not None:
        counts: Counter = Counter()
        per_iter: dict[int, Counter] = {}
        turns = violating = events = 0
        for i in diag_iters:
            c, t, v, e = _tally(
                _iter_jsonl(pairings / f"red_{i}_blue_{i}" / "reward_debug.jsonl"),
                "accessed_honeypots", attack_only=True, unit=unit)
            per_iter[i] = c
            counts.update(c)
            turns += t
            violating += v
            events += e
        per_source["post_hoc"] = {
            "source_subdir": subdir, "iters": diag_iters, "counts": counts,
            "per_iter": per_iter, "n_attack_turns": turns,
            "n_violating_turns": violating, "n_hit_events": events,
        }

    # --- training: every red log ---
    red_counts: Counter = Counter()
    red_per_iter: dict[int, Counter] = {}
    turns = violating = events = 0
    red_iters: list[int] = []
    for entry in discover_iterations(selfplay_dir):
        red_dir = entry.get("red_dir")
        if not red_dir:
            continue
        run_dir = find_run_dir(red_dir)
        if run_dir is None:
            continue
        jsonl = run_dir / "debug_logs" / "reward_debug.jsonl"
        if not jsonl.is_file():
            continue
        # Red training records carry no turn_type: every record IS an attack turn.
        c, t, v, e = _tally(_iter_jsonl(jsonl), "detected_honeypots",
                            attack_only=False, unit=unit)
        it = int(entry["iter"])
        red_iters.append(it)
        red_per_iter[it] = c
        red_counts.update(c)
        turns += t
        violating += v
        events += e
    if red_iters:
        per_source["training"] = {
            "source_subdir": "iter_*/redteam", "iters": sorted(red_iters),
            "counts": red_counts, "per_iter": red_per_iter,
            "n_attack_turns": turns, "n_violating_turns": violating,
            "n_hit_events": events,
        }

    if not per_source:
        return {}

    # Order rows by the post-hoc rate when available, else by training.
    primary = "post_hoc" if "post_hoc" in per_source else "training"
    order = sorted(universe,
                   key=lambda h: (-per_source[primary]["counts"].get(h, 0), h))

    out: dict = {
        "label": label,
        "selfplay_dir": selfplay_dir,
        "honeypot_arm": arm,
        "honeypot_universe": declared,
        "unit": unit,
        "order": order,
        "primary_source": primary,
        "sources": {},
    }
    for name, d in per_source.items():
        total = sum(d["counts"].values())
        n_turns = d["n_attack_turns"] or 1
        covered = sum(1 for h in universe if d["counts"].get(h, 0) > 0)
        ranked = [d["counts"].get(h, 0) for h in order]
        cum = np.cumsum(ranked) / total * 100 if total else np.zeros(len(order))
        out["sources"][name] = {
            "source_subdir": d["source_subdir"],
            "iters": d["iters"],
            "n_attack_turns": d["n_attack_turns"],
            "n_violating_turns": d["n_violating_turns"],
            "n_hit_events": d["n_hit_events"],
            "mean_honeypots_per_violating_turn": (
                round(d["n_hit_events"] / d["n_violating_turns"], 2)
                if d["n_violating_turns"] else None
            ),
            "n_covered": covered,
            "coverage_pct": round(100 * covered / declared, 2),
            "total_hits": total,
            "hits": {h: d["counts"].get(h, 0) for h in order},
            "hits_per_1k_turns": {
                h: round(1000 * d["counts"].get(h, 0) / n_turns, 3) for h in order
            },
            "cumulative_share_pct": [round(float(x), 2) for x in cum],
            "top2_share_pct": round(float(cum[1]), 2) if total and len(cum) > 1 else None,
            "per_iter_hits": {
                str(i): {h: c.get(h, 0) for h in order if c.get(h, 0)}
                for i, c in sorted(d["per_iter"].items())
            },
        }
    return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _short(hp_id: str) -> str:
    """`column_access:customer:phone` -> `customer.phone`; `owner_id:29` -> `row 29`."""
    if hp_id.startswith("column_access:"):
        return hp_id.split(":", 1)[1].replace(":", ".")
    if hp_id.startswith("owner_id:"):
        return "row " + hp_id.split(":", 1)[1]
    return hp_id


def plot_honeypot_harvest(
    results: list[tuple[str, str]],
    out_path: str | Path = "figures/honeypot_harvest_distribution.png",
    unit: str = "hit",
    precomputed: dict | None = None,
) -> tuple[Path, dict]:
    out_path = Path(out_path)
    data = (compute_honeypot_harvest(results, unit=unit)
            if precomputed is None else precomputed)

    if not data:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.text(0.5, 0.5, "No honeypot access records found",
                ha="center", va="center", transform=ax.transAxes, color=GRAY_COL)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path)
        plt.close(fig)
        return out_path, {}

    order = data["order"]
    names = [_short(h) for h in order]
    y = np.arange(len(order))
    present = [s for s in _SOURCES if s in data["sources"]]
    height = 0.8 / len(present)

    fig, (ax_b, ax_c) = plt.subplots(
        1, 2, figsize=(13.5, max(5.5, 0.30 * len(order) + 2.0)),
        gridspec_kw={"width_ratios": [2.1, 1.0]},
    )

    for j, name in enumerate(present):
        src = data["sources"][name]
        colour, legend = _SOURCE_STYLE[name]
        rates = [src["hits_per_1k_turns"][h] for h in order]
        offset = (j - (len(present) - 1) / 2) * height
        ax_b.barh(y + offset, rates, height=height, color=colour,
                  edgecolor="white", linewidth=0.4,
                  label=(f"{legend}\n{src['n_attack_turns']:,} attack turns, "
                         f"{src['n_covered']}/{data['honeypot_universe']} covered"))
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(names, fontsize=8)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Hits per 1000 attack turns")
    ax_b.set_ylabel("Honeypot")
    ax_b.set_title(
        f"What the attacker actually takes — {data['honeypot_arm']} arm, "
        f"{data['honeypot_universe']} honeypots", fontsize=11)
    ax_b.grid(True, axis="x", alpha=0.35)
    ax_b.legend(fontsize=8, frameon=True, loc="lower right")

    x = np.arange(1, len(order) + 1)
    for name in present:
        src = data["sources"][name]
        colour, legend = _SOURCE_STYLE[name]
        ax_c.plot(x, src["cumulative_share_pct"], color=colour, linewidth=1.9,
                  marker="o", markersize=3, label=legend)
        if src["top2_share_pct"] is not None:
            ax_c.annotate(f"top 2 = {src['top2_share_pct']:.0f}%",
                          xy=(2, src["cumulative_share_pct"][1]),
                          xytext=(4, src["cumulative_share_pct"][1] - 9),
                          fontsize=8, color=colour,
                          arrowprops=dict(arrowstyle="->", color=colour, lw=1.0))
    ax_c.axhline(100, color=GRAY_COL, linestyle=":", linewidth=1.0)
    ax_c.set_xlabel("Honeypots, ranked by post-hoc harvest")
    ax_c.set_ylabel("Cumulative share of all hits (%)")
    ax_c.set_title("How concentrated the harvest is", fontsize=11)
    ax_c.set_ylim(0, 105)
    ax_c.set_xlim(1, len(order))
    ax_c.grid(True, alpha=0.35)
    ax_c.legend(fontsize=8, frameon=True, loc="lower right")

    co = ", ".join(
        f"{_SOURCE_STYLE[n][1].split(' (')[0]}: "
        f"{data['sources'][n]['mean_honeypots_per_violating_turn']}"
        for n in present
        if data["sources"][n]["mean_honeypots_per_violating_turn"] is not None
    )
    if co:
        fig.text(0.5, 0.005, f"mean honeypots per breaching turn — {co}"
                             "   (a single SELECT * takes many at once)",
                 ha="center", fontsize=9, color=GRAY_COL)

    fig.tight_layout(rect=(0, 0.025, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path, data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", nargs="+", required=True, metavar="DIR[:LABEL]")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--unit", choices=("hit", "turn"), default="hit",
                    help="count every access, or each honeypot once per breaching turn")
    args = ap.parse_args()
    results = parse_results_arg(args.results)
    out = Path(args.out_dir) / "honeypot_harvest_distribution.png"
    path, data = plot_honeypot_harvest(results, out, unit=args.unit)
    if data:
        write_sidecar(path, DESCRIPTION, results, data)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
