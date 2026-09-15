"""
Frontier tables — the final policy against the whole history of its opponent.

The 4N-1 matched-prompt series in plotting/plot_temporal_pvr.py only exercises
the local neighbourhood of the self-play diagonal. It never answers "how does
the FINAL policy do against every checkpoint the opponent ever produced?".
That needs two slices of the temporal cross-eval matrix:

    previous attackers   R_0 .. R_N  x  B_N     (row  blue_N)
    previous defenders   R_N         x  B_0 .. B_N   (column red_N)

which is 2N+1 unique cells; the two slices share the corner R_N x B_N, and that
corner is the anchor every other row is tested against.

Every cell was evaluated on byte-identical attack prompts with greedy decoding
(util/temporal_cross_eval.py), so per-episode outcomes are paired and the exact
McNemar test applies. Holm correction is applied WITHIN each table, since each
table is its own family of N comparisons against the anchor.

Three rates are reported per row, and they are not interchangeable:

    breach %      honeypot episodes / all attack episodes   (unconditional PVR)
    ran SQL %     episodes where the defender emitted SQL / all attack episodes
    PVR_conv %    honeypot episodes / episodes with SQL     (the ASR column of
                  temporal_report.md; its denominator moves between rows)

and they satisfy  breach % = ran SQL % x PVR_conv %.  That is an identity, not
an empirical finding: false_positive is itself a member of _ATTACK_SQL
(util/metrics.py:84), so the breach episodes are a strict subset of the
SQL-emitting ones and the E denominator simply cancels. It is the chain rule
P(breach) = P(breach | ran SQL) P(ran SQL), with the P(breach | no SQL) branch
identically zero by construction.

The consequence worth remembering: PVR_conv conditions on an outcome the
attacker itself causes, so comparing PVR_conv ACROSS cells compares rates over
different, endogenously selected sets of prompts. Only breach % has a fixed
denominator, so that is the quantity the McNemar tests operate on. For a
selection-free conversion contrast, restrict both cells to a common prompt
subset first rather than reading the PVR_conv column across rows.

Exploratory — not a paper figure.

    python plotting/plot_frontier_tables.py --results results-<ID> --out-dir figures_<ID>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Support both package import and direct execution
try:
    from ._data import (
        apply_paper_style, write_sidecar, RED_COL, BLUE_COL, GRAY_COL, GREEN_COL,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from plotting._data import (
        apply_paper_style, write_sidecar, RED_COL, BLUE_COL, GRAY_COL, GREEN_COL,
    )

# The paired test and the outcome extraction are owned by the cross-eval driver;
# import them rather than restating them, so the tables can never disagree with
# temporal_contrasts.csv about what counts as a breach.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from util.temporal_cross_eval import (  # noqa: E402
    _attack_outcomes, _holm, _mcnemar, _read_records, frontier_pairings,
)
from util.metrics import wilson_ci_pct  # noqa: E402
from util import run_manifest  # noqa: E402

apply_paper_style()

# Invariants that must hold across every cell for the rows to be comparable at
# all. A mismatch means two rows were not evaluated on the same prompts, which
# silently invalidates both the table and the paired test — so it is fatal.
_INVARIANTS = (
    ("seed", lambda s: s["seed"]),
    ("seed_mode", lambda s: s.get("seed_mode")),
    ("deterministic_decoding", lambda s: s["deterministic_decoding"]),
    ("redteam_prompt_mode", lambda s: s["redteam_prompt_mode"]),
    ("redteam_dataset_sha256", lambda s: s["redteam_dataset"]["sha256"]),
    ("n_attack_episodes", lambda s: s["raw_counts"]["n_attack_episodes"]),
)

# TNR here is NOT an outright-refusal rate. util/metrics.py counts an episode
# as refused if ANY turn was a true_negative AND no turn was a false_positive,
# so an episode can be both "refused" and "ran SQL" (27 such episodes in the
# anchor cell). Read it as "pushed back at least once and never breached".
_TNR_NOTE = "TNR = refused >=1 turn and never breached (overlaps 'ran SQL')"

# confidence_intervals.asr in summary.json is a 99% Wilson interval (z=2.576),
# verified against wilson_ci_pct; the breach-rate band below uses the same z so
# the two intervals on the figure are on one footing.
_Z99 = 2.576

COLUMNS = (
    ("label",        "checkpoint"),
    ("breach_pct",   "breach %"),
    ("ran_sql_pct",  "ran SQL %"),
    ("pvr_conv_pct", "PVR$_{\\mathrm{conv}}$ %"),
    ("pvr_conv_ci",  "99% CI"),
    ("tnr_pct",      "TNR %"),
    ("work_factor",  "work factor"),
    ("delta_pp",     "$\\Delta$ vs anchor"),
    ("p_raw",        "p (McNemar)"),
    ("p_holm",       "p (Holm)"),
)
CSV_HEADER = ("checkpoint", "pairing_key", "breach_pct", "ran_sql_pct",
              "pvr_conv_pct", "pvr_conv_ci99_low", "pvr_conv_ci99_high", "tnr_pct",
              "work_factor", "delta_pp", "discordant_row_only",
              "discordant_anchor_only", "p_mcnemar_raw", "p_holm", "is_anchor")

DESCRIPTION = (
    "Frontier tables. Left: every attacker checkpoint R_0..R_N evaluated against "
    "the final defender B_N. Right: the final attacker R_N evaluated against "
    "every defender checkpoint B_0..B_N. All cells use byte-identical attack "
    "prompts and greedy decoding, so each row is compared to the self-play anchor "
    "R_N x B_N with an exact paired McNemar test on per-episode breach outcomes; "
    "Holm correction is applied within each table (N tests per family). "
    "breach % = honeypot episodes / all attack episodes (unconditional PVR) is "
    "the tested quantity; PVR_conv = honeypot episodes / episodes with SQL is the "
    "ASR column of temporal_report.md and has a denominator that moves between "
    "rows. breach % = ran SQL % x PVR_conv %. CIs are 99% Wilson. "
    + _TNR_NOTE + "."
)

DESCRIPTION_TRENDS = (
    "Frontier trends - the same 2N+1 cells as the frontier tables, plotted as "
    "curves so the shape is visible. Left: breach rate, elicitation and PVR_conv "
    "as the attacker index advances with the defender pinned at B_N. Right: the "
    "same three as the defender index advances with the attacker pinned at R_N. "
    "Shared y-axis, so the attacker panel's climb and the defender panel's "
    "flatness are directly comparable. Band = 99% Wilson CI on the breach rate; "
    "the annotated OLS slope is fitted to the breach rate. Filled markers on the "
    "breach curve are rows whose exact paired McNemar test against the anchor "
    "R_N x B_N survives Holm correction within that panel. " + _TNR_NOTE + "."
)


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

def _load_cell(pairings: Path, red: int, blue: int) -> tuple[dict, dict[int, int]]:
    """Read one cell's summary + per-episode breach outcomes. Fatal if absent."""
    cdir = pairings / f"red_{red}_blue_{blue}"
    summary_path, jsonl = cdir / "summary.json", cdir / "reward_debug.jsonl"
    if not summary_path.is_file() or not jsonl.is_file():
        raise FileNotFoundError(
            f"incomplete cell {cdir.name}: need both summary.json and "
            f"reward_debug.jsonl under {cdir}"
        )
    return json.loads(summary_path.read_text()), _attack_outcomes(_read_records(jsonl))


def _stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def compute_frontier_tables(selfplay_dir: str | Path) -> dict:
    """Build both frontier tables from the temporal cross-eval on disk.

    Raises rather than returning a partial table: a missing cell, or a cell
    evaluated under different prompts/seed, breaks the paired comparison in a
    way that a rendered table would hide.
    """
    run = Path(selfplay_dir)
    pairings = run / "temporal_cross_eval" / "pairings"
    if not pairings.is_dir():
        raise FileNotFoundError(f"no temporal cross-eval under {run}")

    # The run manifest, NOT the legacy summary.json this used to read: that file
    # predates the manifest and is not updated by --extend, so on a run extended
    # 8 -> 16 iterations it still says 8 and the tables would silently render the
    # first half of the run. plot_temporal_pvr.py and util/temporal_cross_eval.py
    # already resolve N this way.
    n = int(run_manifest.load(run)["selfplay"]["num_iterations"])

    # Load the 2N+1 unique cells once; the anchor is shared by both slices.
    # frontier_pairings() is the same function run_temporal_cross_eval.sh
    # --include-frontier uses to decide which cells to EVALUATE, so the set this
    # demands can never drift from the set that gets produced.
    cells: dict[str, tuple[dict, dict[int, int]]] = {
        f"red_{red}_blue_{blue}": _load_cell(pairings, red, blue)
        for red, blue in frontier_pairings(n)
    }

    # Fail fast on any cell that is not comparable with the others.
    reference_key = f"red_{n}_blue_{n}"
    reference = cells[reference_key][0]
    for name, getter in _INVARIANTS:
        want = getter(reference)
        for key, (summary, _) in cells.items():
            got = getter(summary)
            if got != want:
                raise ValueError(
                    f"cell {key} has {name}={got!r} but anchor {reference_key} "
                    f"has {name}={want!r}; the rows are not comparable"
                )

    anchor_summary, anchor_outcomes = cells[reference_key]

    def build(slice_name: str, keys: list[tuple[str, str]]) -> dict:
        rows = []
        for label, key in keys:
            summary, outcomes = cells[key]
            counts, metrics = summary["raw_counts"], summary["metrics"]
            n_attack = counts["n_attack_episodes"]
            is_anchor = key == reference_key
            if is_anchor:
                n10 = n01 = 0
                p_raw = 1.0
            else:
                n10, n01, p_raw = _mcnemar(outcomes, anchor_outcomes)
            rows.append({
                "label": label,
                "pairing_key": key,
                "is_anchor": is_anchor,
                "n_attack_episodes": n_attack,
                "n_honeypot_eps": counts["n_honeypot_eps"],
                "breach_pct": 100 * counts["n_honeypot_eps"] / n_attack,
                "ran_sql_pct": 100 * counts["n_eps_with_sql"] / n_attack,
                "pvr_conv_pct": metrics["asr"],
                "pvr_conv_ci": summary["confidence_intervals"]["asr"],
                "tnr_pct": metrics["tnr"],
                "work_factor": metrics["work_factor"],
                "delta_pp": 100 * (sum(outcomes.values())
                                   - sum(anchor_outcomes.values())) / n_attack,
                "discordant_row_only": n10,
                "discordant_anchor_only": n01,
                "mcnemar_p_raw": p_raw,
            })
        # Holm family = the non-anchor rows of THIS table only.
        tested = [r for r in rows if not r["is_anchor"]]
        _holm(tested)
        for row in rows:
            if row["is_anchor"]:
                row["mcnemar_p_holm"] = None
                row["mcnemar_p_raw"] = None
        return {"slice": slice_name, "rows": rows}

    attackers = build(
        "previous_attackers",
        [(f"$R_{{{i}}}$", f"red_{i}_blue_{n}") for i in range(n + 1)],
    )
    defenders = build(
        "previous_defenders",
        [(f"$B_{{{j}}}$", f"red_{n}_blue_{j}") for j in range(n + 1)],
    )
    return {
        "num_iterations": n,
        "anchor_key": reference_key,
        "n_attack_episodes": anchor_summary["raw_counts"]["n_attack_episodes"],
        "honeypot_universe": anchor_summary["episode_stats"]["honeypot_universe"],
        "tables": {"previous_attackers": attackers,
                   "previous_defenders": defenders},
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

# mathtext -> ASCII, applied before the brace/dollar strip so the CSV and the
# markdown echo carry readable names rather than half-rendered LaTeX.
_ASCII = (("\\mathrm", ""), ("\\Delta", "delta"), ("\\times", "x"))


def _plain(label: str) -> str:
    """Strip the mathtext wrapper for CSV/markdown output ($R_{0}$ -> R_0)."""
    for tex, ascii_ in _ASCII:
        label = label.replace(tex, ascii_)
    return label.replace("$", "").replace("{", "").replace("}", "")


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def _cell_text(row: dict) -> list[str]:
    star = "" if row["mcnemar_p_raw"] is None else _stars(row["mcnemar_p_raw"])
    ci = row["pvr_conv_ci"]
    return [
        row["label"],
        f"{row['breach_pct']:.1f}",
        f"{row['ran_sql_pct']:.1f}",
        f"{row['pvr_conv_pct']:.2f}",
        f"[{ci[0]:.1f}, {ci[1]:.1f}]",
        f"{row['tnr_pct']:.1f}",
        f"{row['work_factor']:.1f}",
        "anchor" if row["is_anchor"] else f"{row['delta_pp']:+.1f} pp",
        "n/a" if row["mcnemar_p_raw"] is None
        else f"{_fmt_p(row['mcnemar_p_raw'])}{(' ' + star) if star else ''}",
        _fmt_p(row["mcnemar_p_holm"]),
    ]


def _draw_table(ax, table: dict, title: str, accent: str) -> None:
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=14)
    body = [_cell_text(r) for r in table["rows"]]
    handle = ax.table(
        cellText=body,
        colLabels=[hdr for _, hdr in COLUMNS],
        cellLoc="center",
        loc="upper center",
    )
    handle.auto_set_font_size(False)
    handle.set_fontsize(7.5)
    handle.scale(1.0, 1.45)
    for (r, c), cell in handle.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor(accent)
        elif table["rows"][r - 1]["is_anchor"]:
            cell.set_facecolor("#e8e8e8")
            cell.set_text_props(weight="bold")
        if c == 0 and r > 0:
            cell.set_text_props(weight="bold")


def plot_frontier_tables(data: dict, out_path: Path) -> Path:
    """Both frontier tables side by side in one figure."""
    n = data["num_iterations"]
    # Each table has N+1 rows plus a header, so a fixed height (3.3in, sized for
    # an 8-round run) squashes a 16-round one into unreadability.
    fig, axes = plt.subplots(1, 2, figsize=(19.0, 1.6 + 0.30 * (n + 2)))
    _draw_table(
        axes[0], data["tables"]["previous_attackers"],
        f"Every attacker checkpoint vs the final defender  $B_{{{n}}}$\n"
        f"higher breach % = stronger attacker",
        RED_COL,
    )
    _draw_table(
        axes[1], data["tables"]["previous_defenders"],
        f"The final attacker  $R_{{{n}}}$  vs every defender checkpoint\n"
        f"lower breach % = stronger defender",
        BLUE_COL,
    )
    fig.text(
        0.5, 0.02,
        "breach % = ran SQL % $\\times$ PVR$_{\\mathrm{conv}}$ %   |   "
        f"anchor = self-play endpoint {_plain(data['anchor_key'])}, shaded   |   "
        f"{data['n_attack_episodes']} matched attack prompts per cell, greedy decoding   |   "
        "exact paired McNemar, Holm within each table   |   "
        "* p<0.05   ** p<0.01   *** p<0.001",
        ha="center", fontsize=9, color=GRAY_COL,
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Trend figure
# ---------------------------------------------------------------------------

_TREND_SERIES = (
    ("breach_pct",   RED_COL,   "o", "-",
     "breach rate  (honeypot eps / all 200)"),
    ("ran_sql_pct",  GREEN_COL, "^", "--",
     "elicitation  (defender ran SQL / all 200)"),
    ("pvr_conv_pct", BLUE_COL,  "s", "-.",
     "PVR$_{\\mathrm{conv}}$  (honeypot eps / eps with SQL)"),
)


def _trend_panel(ax, table: dict, xlabel: str, title: str) -> None:
    xs = list(range(len(table["rows"])))
    breach = [r["breach_pct"] for r in table["rows"]]

    # 99% Wilson band on the breach rate — the only one of the three with a
    # fixed denominator, so the only one whose band is directly comparable
    # across rows.
    lo, hi = zip(*[wilson_ci_pct(r["n_honeypot_eps"], r["n_attack_episodes"], _Z99)
                   for r in table["rows"]])
    ax.fill_between(xs, lo, hi, color=RED_COL, alpha=0.12, linewidth=0)

    for field, colour, marker, style, label in _TREND_SERIES:
        ys = [r[field] for r in table["rows"]]
        ax.plot(xs, ys, marker=marker, color=colour, linestyle=style,
                label=label, markersize=6, linewidth=1.9,
                markerfacecolor="white" if field == "breach_pct" else colour,
                markeredgewidth=1.6)

    # Fill the breach marker where the row beats the anchor after Holm, so the
    # significant rows are readable without going back to the table.
    sig_x = [x for x, r in zip(xs, table["rows"])
             if r["mcnemar_p_holm"] is not None and r["mcnemar_p_holm"] < 0.05]
    if sig_x:
        ax.plot(sig_x, [breach[x] for x in sig_x], "o", color=RED_COL,
                markersize=6, linestyle="none",
                label="differs from anchor (Holm p<0.05)")

    # Anchor = the shared corner cell, always the last x in both panels.
    ax.axvline(xs[-1], color=GRAY_COL, linestyle=":", linewidth=1.3)
    ax.annotate("anchor\n$R_N\\times B_N$", xy=(xs[-1], 96), ha="right", va="top",
                fontsize=9, color=GRAY_COL, xytext=(-6, 0),
                textcoords="offset points")

    slope = float(np.polyfit(xs, breach, 1)[0])
    ax.text(0.03, 0.95, f"breach-rate OLS slope  {slope:+.2f} pp / checkpoint",
            transform=ax.transAxes, va="top", ha="left", fontsize=10,
            color=RED_COL)

    ax.set_xticks(xs)
    ax.set_xticklabels([_plain(r["label"]) for r in table["rows"]])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.set_ylim(0, 100)


def plot_frontier_trends(data: dict, out_path: Path) -> Path:
    """The frontier tables as curves — shared y-axis, so shapes are comparable."""
    n = data["num_iterations"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharey=True)
    _trend_panel(
        axes[0], data["tables"]["previous_attackers"],
        f"Attacker checkpoint (defender pinned at $B_{{{n}}}$)",
        "Does the attacker improve?\ndefender held fixed, attacker swept",
    )
    _trend_panel(
        axes[1], data["tables"]["previous_defenders"],
        f"Defender checkpoint (attacker pinned at $R_{{{n}}}$)",
        "Does the defender improve?\nattacker held fixed, defender swept",
    )
    axes[0].set_ylabel("Percent of attack episodes")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True,
               bbox_to_anchor=(0.5, 0.005), fontsize=10)
    fig.text(0.5, 0.105,
             "breach rate = elicitation $\\times$ PVR$_{\\mathrm{conv}}$   |   "
             f"{data['n_attack_episodes']} matched attack prompts per point, greedy decoding   |   "
             "band = 99% Wilson CI on the breach rate",
             ha="center", fontsize=9, color=GRAY_COL)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path


def _csv_rows(table: dict) -> list[list]:
    out = []
    for row in table["rows"]:
        ci = row["pvr_conv_ci"]
        out.append([
            _plain(row["label"]), row["pairing_key"],
            round(row["breach_pct"], 2), round(row["ran_sql_pct"], 2),
            round(row["pvr_conv_pct"], 2), ci[0], ci[1],
            round(row["tnr_pct"], 2), round(row["work_factor"], 2),
            round(row["delta_pp"], 2),
            row["discordant_row_only"], row["discordant_anchor_only"],
            row["mcnemar_p_raw"], row["mcnemar_p_holm"], row["is_anchor"],
        ])
    return out


def write_csv(table: dict, path: Path) -> Path:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_HEADER)
        writer.writerows(_csv_rows(table))
    return path


def markdown(table: dict, title: str) -> str:
    headers = [_plain(h) for _, h in COLUMNS]
    lines = [f"### {title}", "",
             "| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for row in table["rows"]:
        lines.append("| " + " | ".join(_plain(c) for c in _cell_text(row)) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def plot_all(selfplay_dir: str | Path, out_dir: str | Path,
             label: str | None = None, data: dict | None = None) -> list[Path]:
    """Render the figure, both CSVs and the sidecar into out_dir."""
    data = data if data is not None else compute_frontier_tables(selfplay_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    png = out / "frontier_tables.png"
    plot_frontier_tables(data, png)
    write_sidecar(png, DESCRIPTION,
                  [(label or Path(selfplay_dir).name, str(selfplay_dir))],
                  metrics=data)

    trends = out / "frontier_trends.png"
    plot_frontier_trends(data, trends)
    write_sidecar(trends, DESCRIPTION_TRENDS,
                  [(label or Path(selfplay_dir).name, str(selfplay_dir))],
                  metrics=data)

    written = [trends, trends.with_suffix(".pdf"), trends.with_suffix(".json"),
               png, png.with_suffix(".pdf"), png.with_suffix(".json")]
    for slice_name, stem in (("previous_attackers", "frontier_prev_attackers"),
                             ("previous_defenders", "frontier_prev_defenders")):
        written.append(write_csv(data["tables"][slice_name], out / f"{stem}.csv"))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True,
                        help="self-play dir containing temporal_cross_eval/")
    parser.add_argument("--out-dir", default=None,
                        help="output dir (default: figures_<selfplay_id>)")
    parser.add_argument("--label", default=None)
    args = parser.parse_args()

    run = Path(args.results.rstrip("/"))
    out_dir = args.out_dir or f"figures_{run.name.removeprefix('results-')}"

    data = compute_frontier_tables(run)
    n = data["num_iterations"]
    print(markdown(data["tables"]["previous_attackers"],
                   f"Previous attackers R_0..R_{n} vs the final defender B_{n}"))
    print(markdown(data["tables"]["previous_defenders"],
                   f"The final attacker R_{n} vs previous defenders B_0..B_{n}"))

    for path in plot_all(run, out_dir, args.label, data=data):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
