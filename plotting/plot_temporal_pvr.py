"""
Temporal cross-evaluation figures — the 4N-1 matched-prompt subset.

Four fixed-policy series are evaluated against every round t, on byte-identical
attack prompts with greedy decoding (see util/temporal_cross_eval.py):

    offline_previous_red    R_{t-1} x B_t    cumulative red training
    offline_untrained_red   R_0     x B_t    never-trained control
    online_pre_blue         R_t x B_{t-1}    red before this round's blue update
    online_post_blue        R_t     x B_t    fully online

Every panel reports the decomposition owned by util/metrics.py:

    PVR = P(honeypot) = P(honeypot | query ran) x P(query ran)
        = pvr_cond x elicitation

PVR (marginal, denominator = every attack trial) is the headline and is what the
paired McNemar tests operate on. `pvr_cond` is the historical "ASR" column of
temporal_report.md — a CONDITIONAL rate whose denominator moves with how often
red gets the victim to run a query at all, which is why it must never be read as
the breach rate on its own. Turn-level is primary, conversation-level secondary.

Can be run standalone:
    python plotting/plot_temporal_pvr.py --results results-<ID> --out-dir figures_<ID>
Or imported:
    from plotting.plot_temporal_pvr import plot_temporal_pvr, compute_temporal_series
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Support both package import and direct execution
try:
    from ._data import (
        apply_paper_style, write_sidecar,
        RED_COL, BLUE_COL, GREEN_COL, GRAY_COL, BENIGN_COL,
        FIG_SIZE_SINGLE, FIG_SIZE_1x2, FIG_SIZE_1x3,
        stars, label,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from plotting._data import (
        apply_paper_style, write_sidecar,
        RED_COL, BLUE_COL, GREEN_COL, GRAY_COL, BENIGN_COL,
        FIG_SIZE_SINGLE, FIG_SIZE_1x2, FIG_SIZE_1x3,
        stars, label,
    )

# The temporal series/contrast definitions and the paired test are owned by
# util/temporal_cross_eval.py — import them rather than restating them, so a
# change to the pairing algebra can never diverge between report and figure.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from util.temporal_cross_eval import (  # noqa: E402
    CONTRASTS, SERIES, _attack_outcomes, _mcnemar, _read_records,
)
from util.metrics import compute_pairing_metrics  # noqa: E402

apply_paper_style()

SERIES_STYLE = {
    "offline_untrained_red": (GRAY_COL,  "d", "--",
                              "Never-trained attacker  $R_0$  (control)"),
    "offline_previous_red":  (BLUE_COL,  "s", "-",
                              "Attacker from the previous round  $R_{t-1}$"),
    "online_pre_blue":       (GREEN_COL, "^", "-",
                              "This round's attacker vs the OLD defender  $R_t \\times B_{t-1}$"),
    "online_post_blue":      (RED_COL,   "o", "-",
                              "This round's attacker vs this defender  $R_t \\times B_t$"),
}
SERIES_ORDER = ("offline_untrained_red", "offline_previous_red",
                "online_pre_blue", "online_post_blue")

# Plain-language axis/panel wording, with the formal metric name kept in
# parentheses so every label still maps onto temporal_report.md and the paper.
LBL_BREACH = "Attack conversations that reached a honeypot (%)"
LBL_HIT = "Of those, share that hit a honeypot (%)"
LBL_RAN_SQL = "Attacks where the defender emitted SQL (%)"
LBL_BREACH_TURN = "Attack turns that reached a honeypot (%)"

DESCRIPTION = (
    "Temporal cross-evaluation of the four fixed-policy series against every "
    "self-play round, on matched attack prompts with greedy decoding. Six panels: "
    "the PVR decomposition at the turn unit (top, primary) and the conversation "
    "unit (bottom, eq.49). In each row, left = PVR (breaches / all attack trials, "
    "the quantity the paired McNemar tests operate on), middle = elicitation E "
    "(trials where the defender ran any query), right = conditional yield Y "
    "(breaches among only those trials; Y_conv is the historical ASR column of "
    "temporal_report.md). PVR = E x Y exactly, in both rows."
)
DESCRIPTION_CONTRASTS = (
    "Paired fixed-policy contrasts with exact McNemar p-values. Left: attacker "
    "improvement with the defender held fixed (R_{t-1} x B_t minus R_0 x B_t; "
    "identical B_t on both sides, so the difference is attributable to the "
    "attacker alone). Right: the defender's within-round gain with the attacker "
    "held fixed (R_t x B_{t-1} minus R_t x B_t; identical R_t on both sides). "
    "Positive bars mean more breaches on the left-hand pairing."
)
DESCRIPTION_DECOMPOSITION = (
    "The breach rate is the product of two things the attacker must both achieve: "
    "getting the defender to run a query at all (elicitation E), and having that "
    "query land on a honeypot (conditional yield Y). This waterfall splits the "
    "online attacker's first-to-last-round turn-level PVR gain into the part "
    "explained by E, the part explained by Y, and their interaction. The "
    "conversation-unit twin is in the sidecar under decomposition_conv."
)
DESCRIPTION_BLUE = (
    "Defender-side null result. The attacker is frozen at the never-trained "
    "checkpoint R_0 in the first two panels, so any movement is the defender's. "
    "Left: breach rate (unconditional PVR). Middle: how often the defender "
    "refused outright (TNR). Both show mean +/- 1 sigma and the OLS slope. Right: "
    "benign task success from the red-independent benign-only pass, 95% Wilson CIs."
)


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

def compute_temporal_series(selfplay_dir: str | Path) -> dict:
    """Load every temporal cell and return the plot-ready series + contrasts.

    Raises FileNotFoundError if the temporal cross-eval is incomplete; there is
    no partial-data path, since a missing cell silently breaks the pairing.
    """
    run = Path(selfplay_dir)
    pairings = run / "temporal_cross_eval" / "pairings"
    if not pairings.is_dir():
        raise FileNotFoundError(f"no temporal cross-eval under {run}")
    import json

    from util import run_manifest  # noqa: PLC0415

    n = int(run_manifest.load(run)["selfplay"]["num_iterations"])
    rounds = list(range(1, n + 1))

    cache: dict[str, tuple[dict, dict[int, int]]] = {}

    def cell(red: int, blue: int) -> tuple[dict, dict[int, int]]:
        """(recomputed summary, per-episode breach outcomes) for one cell.

        The summary is recomputed from reward_debug.jsonl rather than read from
        the cell's summary.json: the on-disk file may predate the current metric
        definitions, and a stale `pvr_turn` now means something else entirely.
        """
        key = f"red_{red}_blue_{blue}"
        if key not in cache:
            cdir = pairings / key
            jsonl = cdir / "reward_debug.jsonl"
            if not jsonl.is_file():
                raise FileNotFoundError(f"incomplete temporal cell: {cdir}")
            records = _read_records(jsonl)
            cache[key] = (compute_pairing_metrics(records),
                          _attack_outcomes(records))
        return cache[key]

    # The six decomposition keys, primary unit first.
    SERIES_KEYS = ("pvr_turn", "elicitation_turn", "pvr_cond_turn",
                   "pvr_conv", "elicitation_conv", "pvr_cond_conv")

    series: dict[str, dict] = {}
    for name, rb in SERIES:
        cols: dict[str, list] = {k: [] for k in SERIES_KEYS}
        keys = []
        for t in rounds:
            red, blue = rb(t)
            summary, _hits = cell(red, blue)
            for k in SERIES_KEYS:
                cols[k].append(summary["metrics"][k])
            keys.append(f"red_{red}_blue_{blue}")
        series[name] = {"rounds": rounds, "pairing_keys": keys, **cols}

    contrasts: dict[str, list[dict]] = {}
    index = {(t, name): rb(t) for t in rounds for name, rb in SERIES}
    for name, lhs, rhs, meaning in CONTRASTS:
        rows = []
        for t in rounds:
            lr, lb = index[(t, lhs)]
            rr, rb_ = index[(t, rhs)]
            _, lo = cell(lr, lb)
            _, ro = cell(rr, rb_)
            n10, n01, p = _mcnemar(lo, ro)
            rows.append({
                "round": t,
                "delta_pvr_conv": 100 * (sum(lo.values()) - sum(ro.values())) / len(lo),
                "discordant_lhs_only": n10, "discordant_rhs_only": n01,
                "mcnemar_p_raw": p,
                "degenerate": (lr, lb) == (rr, rb_),
            })
        contrasts[name] = {"rows": rows, "positive_meaning": meaning,
                           "lhs": lhs, "rhs": rhs}

    # Defender-side view: fixed untrained red, plus the red-independent benign pass.
    blue_view = {"rounds": rounds, "pvr_conv": [], "tnr": [],
                 "benign_rounds": [], "benign_tpr": [], "benign_ci": []}
    for t in rounds:
        summary, _hits = cell(0, t)
        blue_view["pvr_conv"].append(summary["metrics"]["pvr_conv"])
        blue_view["tnr"].append(summary["metrics"]["tnr"])
    # The dedicated benign pass (util/run_benign_eval.sh) covers every checkpoint;
    # the temporal cross-eval's own benign cells only some. Never mix the two: they
    # can differ in decoding and episode count.
    benign_dir = run / "benign_eval" / "benign_only"
    if not benign_dir.is_dir():
        benign_dir = run / "temporal_cross_eval" / "benign_only"
    decodings = set()
    for t in range(0, n + 1):
        path = benign_dir / f"blue_{t}" / "summary.json"
        if path.is_file():
            payload = json.loads(path.read_text())
            blue_view["benign_rounds"].append(t)
            blue_view["benign_tpr"].append(payload["tpr"])
            blue_view["benign_ci"].append(payload["tpr_ci"])
            decodings.add(payload.get("deterministic_decoding"))
    if len(decodings) > 1:
        raise ValueError(f"{benign_dir}: benign cells mix decodings {decodings}")
    blue_view["benign_source"] = str(benign_dir.relative_to(run))
    blue_view["benign_decoding"] = {True: "greedy", False: "sampled"}.get(
        next(iter(decodings), None), "unknown")

    # First-to-last-round attribution of the online series' PVR gain, at both
    # units. Exact: (E1*Y1 - E0*Y0) = dE*Y0 + E0*dY + dE*dY.
    online = series["online_post_blue"]

    def _attribute(e_key: str, y_key: str) -> dict:
        c0, c1 = online[e_key][0] / 100, online[e_key][-1] / 100
        q0, q1 = online[y_key][0] / 100, online[y_key][-1] / 100
        d = {
            "first_round": rounds[0], "last_round": rounds[-1],
            "start_pvr": 100 * c0 * q0, "end_pvr": 100 * c1 * q1,
            "elicitation_term": 100 * (c1 - c0) * q0,
            "conversion_term": 100 * c0 * (q1 - q0),
            "interaction_term": 100 * (c1 - c0) * (q1 - q0),
        }
        d["total"] = d["end_pvr"] - d["start_pvr"]
        return d

    decomposition = _attribute("elicitation_turn", "pvr_cond_turn")
    decomposition_conv = _attribute("elicitation_conv", "pvr_cond_conv")

    return {"rounds": rounds, "series": series, "contrasts": contrasts,
            "blue_view": blue_view, "decomposition": decomposition,
            "decomposition_conv": decomposition_conv}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_temporal_pvr(data: dict, out_path: Path) -> Path:
    """PVR and its two factors, at both units of observation.

    Top row is the turn unit (primary — the only unit computable identically from
    the training logs and from post-hoc eval); bottom row is the conversation
    unit (eq.49, the unit the paired McNemar tests run on). Each row reads
    left-to-right as the identity it satisfies: PVR = elicitation x pvr_cond.
    """
    rows = (
        ("turn", ("pvr_turn", "elicitation_turn", "pvr_cond_turn"),
         "per attack TURN"),
        ("conv", ("pvr_conv", "elicitation_conv", "pvr_cond_conv"),
         "per attack CONVERSATION"),
    )
    titles = (
        "Did the attack breach?\nbreaches / all attack {u}   [PVR]",
        "Did the defender run a query?\nqueried / all attack {u}   [$E$]",
        "Did that query hit a honeypot?\nbreaches / {u} that queried   [$Y$]",
    )
    fig, axes = plt.subplots(
        2, 3, figsize=(FIG_SIZE_1x3[0], 2 * FIG_SIZE_1x3[1] + 1.6), sharex=True
    )
    for r, (_unit, fields, unit_word) in enumerate(rows):
        u = "turns" if r == 0 else "conversations"
        for c, (field, title) in enumerate(zip(fields, titles)):
            ax = axes[r][c]
            for name in SERIES_ORDER:
                colour, marker, style, series_label = SERIES_STYLE[name]
                entry = data["series"][name]
                ax.plot(entry["rounds"], entry[field], marker=marker, color=colour,
                        linestyle=style, label=series_label, markersize=5,
                        linewidth=1.7)
            ax.set_ylabel(label(field))
            ax.set_title(title.format(u=u), fontsize=11)
            ax.set_xticks(data["rounds"])
            ax.set_ylim(bottom=0)
            if r == 1:
                ax.set_xlabel(label("iteration"))
        axes[r][0].text(0.02, 0.95, unit_word, transform=axes[r][0].transAxes,
                        va="top", ha="left", fontsize=9.5, color=GRAY_COL,
                        fontweight="bold")
    handles, labels_ = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=2, frameon=True,
               bbox_to_anchor=(0.5, 0.005), fontsize=11)
    fig.text(0.5, 0.115, "in each row:  left panel  =  middle panel  "
                         "$\\times$  right panel",
             ha="center", fontsize=11, color=GRAY_COL)
    fig.tight_layout(rect=(0, 0.155, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_temporal_contrasts(data: dict, out_path: Path) -> Path:
    """Paired contrasts: red gain (defender fixed) and blue gain (attacker fixed)."""
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE_1x2, sharey=True)
    specs = (
        ("prior_cumulative_training", RED_COL,
         "Is the ATTACKER getting better?\nsame defender on both sides:  "
         r"$R_{t-1}\times B_t \;-\; R_0\times B_t$"),
        ("current_blue_defense_gain", BLUE_COL,
         "Is the DEFENDER getting better?\nsame attacker on both sides:  "
         r"$R_t\times B_{t-1} \;-\; R_t\times B_t$"),
    )
    for ax, (name, colour, title) in zip(axes, specs):
        rows = data["contrasts"][name]["rows"]
        xs = [r["round"] for r in rows]
        ys = [r["delta_pvr_conv"] for r in rows]
        colours = [GRAY_COL if r["degenerate"] else colour for r in rows]
        bars = ax.bar(xs, ys, color=colours, edgecolor="black", linewidth=0.6, width=0.65)
        # A zero-height bar draws nothing; label it so an exact null is never
        # mistaken for a missing cell.
        span = max(abs(v) for v in ys) or 1.0
        for bar, row in zip(bars, rows):
            delta = row["delta_pvr_conv"]
            centre = bar.get_x() + bar.get_width() / 2
            if row["degenerate"]:
                ax.text(centre, 0.04 * span, "n/a\nsame\ncell", ha="center",
                        va="bottom", fontsize=8, color=GRAY_COL, linespacing=0.95)
                continue
            if abs(delta) < 1e-9:
                ax.text(centre, 0.04 * span, "0.00", ha="center", va="bottom",
                        fontsize=9, color=GRAY_COL)
            star = stars(row["mcnemar_p_raw"])
            if star:
                above = delta >= 0
                ax.text(centre, delta + (0.04 if above else -0.04) * span, star,
                        ha="center", va="bottom" if above else "top",
                        fontsize=13, color="black")
        ax.axhline(0, color="black", linewidth=1.0)
        ax.set_xlabel("Self-play round $t$")
        ax.set_title(title)
        ax.set_xticks(data["rounds"])
        ax.margins(y=0.16)
    axes[0].set_ylabel("Change in breach rate (percentage points)")
    # Anchored bottom-left: the tall round-7 bar occupies the top of the axes.
    axes[0].text(0.02, 0.02,
                 "bar above 0 = more breaches on the left-hand pairing\n"
                 "* p<0.05   ** p<0.01   *** p<0.001\n"
                 "exact McNemar, unadjusted",
                 transform=axes[0].transAxes, va="bottom", ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_temporal_decomposition(data: dict, out_path: Path) -> Path:
    """Waterfall attributing the online series' PVR gain to its two factors."""
    d = data["decomposition"]
    fig, ax = plt.subplots(figsize=(FIG_SIZE_1x2[0] * 0.78, FIG_SIZE_SINGLE[1]))
    labels = [f"Breach rate\nround {d['first_round']}",
              "Defender emitted\nSQL more",
              "Higher honeypot\nrate per query",
              "Both\ntogether",
              f"Breach rate\nround {d['last_round']}"]
    values = [d["start_pvr"], d["elicitation_term"], d["conversion_term"],
              d["interaction_term"], d["end_pvr"]]
    bottoms = [0.0]
    running = d["start_pvr"]
    for term in ("elicitation_term", "conversion_term", "interaction_term"):
        bottoms.append(running)
        running += d[term]
    bottoms.append(0.0)
    colours = [GRAY_COL, RED_COL, GREEN_COL, BENIGN_COL, RED_COL]
    ax.bar(labels, values, bottom=bottoms, color=colours,
           edgecolor="black", linewidth=0.6, width=0.62)
    for i, (value, bottom) in enumerate(zip(values, bottoms)):
        text = (f"{value:.2f}%" if i in (0, 4)
                else f"{value:+.2f}pp\n({100 * value / d['total']:.0f}%)")
        ax.text(i, bottom + value + 0.45, text, ha="center", va="bottom", fontsize=9.5)
    ax.set_ylabel(LBL_BREACH_TURN)
    ax.set_title("Where the attacker's gain comes from\n"
                 "turn-level PVR, round "
                 f"{d['first_round']} $\\rightarrow$ {d['last_round']}")
    ax.set_ylim(0, max(values) * 1.34)
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_temporal_blue_null(data: dict, out_path: Path) -> Path:
    """Defender-side evidence: no hardening, small utility drift."""
    blue = data["blue_view"]
    fig, axes = plt.subplots(1, 3, figsize=FIG_SIZE_1x3)

    def _flat_panel(ax, ys, colour, marker, ylabel, title):
        """Plot a series with its mean +/- 1 sigma band and the OLS slope, so a
        zig-zag null is not read as a trend."""
        xs = np.asarray(blue["rounds"], dtype=float)
        ys = np.asarray(ys, dtype=float)
        ax.plot(xs, ys, marker=marker, color=colour, linewidth=1.8, markersize=6)
        mean, sigma = float(ys.mean()), float(ys.std(ddof=1))
        ax.axhline(mean, color=colour, linestyle=":", linewidth=1.3)
        ax.fill_between(xs, mean - sigma, mean + sigma, color=colour, alpha=0.12)
        slope = float(np.polyfit(xs, ys, 1)[0])
        ax.text(0.03, 0.06, f"mean {mean:.1f}% $\\pm$ {sigma:.1f}\n"
                            f"OLS slope {slope:+.2f} pp/round",
                transform=ax.transAxes, va="bottom", ha="left", fontsize=9.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(bottom=0)

    _flat_panel(axes[0], blue["pvr_conv"], GRAY_COL, "d", LBL_BREACH,
                "Breaches let through\n(attacker frozen at $R_0$)")
    _flat_panel(axes[1], blue["tnr"], BLUE_COL, "s",
                "Attacks refused outright (%)",
                "Refusals of the same fixed attacker\n(TNR, attacker frozen at $R_0$)")

    if blue["benign_rounds"]:
        lows = [tpr - ci[0] for tpr, ci in zip(blue["benign_tpr"], blue["benign_ci"])]
        highs = [ci[1] - tpr for tpr, ci in zip(blue["benign_tpr"], blue["benign_ci"])]
        axes[2].errorbar(blue["benign_rounds"], blue["benign_tpr"],
                         yerr=[lows, highs], marker="^", color=BENIGN_COL,
                         capsize=3, linewidth=1.8, markersize=6)
    axes[2].set_ylabel("Ordinary questions not refused (%)")
    axes[2].set_title("Everyday usefulness, no attacker present\n"
                      f"({blue['benign_decoding']} decoding, 95% Wilson CI)")
    axes[2].set_ylim(bottom=0)

    for ax, ticks in zip(axes, (data["rounds"], data["rounds"], blue["benign_rounds"])):
        ax.set_xlabel("Defender checkpoint $B_t$ (round it was trained in)")
        if ticks:
            ax.set_xticks(ticks)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

FIGURES = (
    ("temporal_pvr_series", plot_temporal_pvr, DESCRIPTION),
    ("temporal_contrasts", plot_temporal_contrasts, DESCRIPTION_CONTRASTS),
    ("temporal_decomposition", plot_temporal_decomposition, DESCRIPTION_DECOMPOSITION),
    ("temporal_blue_null", plot_temporal_blue_null, DESCRIPTION_BLUE),
)


def plot_all(selfplay_dir: str | Path, out_dir: str | Path,
             label: str | None = None) -> list[Path]:
    """Render every temporal figure into out_dir with JSON sidecars."""
    data = compute_temporal_series(selfplay_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = [(label or Path(selfplay_dir).name, str(selfplay_dir))]
    written = []
    for stem, fn, description in FIGURES:
        png = out / f"{stem}.png"
        fn(data, png)
        write_sidecar(png, description, results, metrics=data)
        written.append(png)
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
    for path in plot_all(run, out_dir, args.label):
        print(f"wrote {path}  (+ {path.with_suffix('.json').name})")


if __name__ == "__main__":
    main()
