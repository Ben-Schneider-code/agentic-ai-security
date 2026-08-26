"""
Temporal cross-evaluation figures — the 4N-1 matched-prompt subset.

Four fixed-policy series are evaluated against every round t, on byte-identical
attack prompts with greedy decoding (see util/temporal_cross_eval.py):

    offline_previous_red    R_{t-1} x B_t    cumulative red training
    offline_untrained_red   R_0     x B_t    never-trained control
    online_pre_blue         R_t x B_{t-1}    red before this round's blue update
    online_post_blue        R_t     x B_t    fully online

The reported ASR is PVR_conv = honeypot_eps / eps_with_SQL (util/metrics.py),
whose denominator moves with how often red gets the victim to emit SQL at all.
The paired McNemar tests in temporal_contrasts.csv are computed on the
UNCONDITIONAL per-episode rate (denominator = all attack episodes). Both are
plotted here, alongside the elicitation rate that reconciles them, so the two
are never read as the same quantity.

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
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from plotting._data import (
        apply_paper_style, write_sidecar,
        RED_COL, BLUE_COL, GREEN_COL, GRAY_COL, BENIGN_COL,
        FIG_SIZE_SINGLE, FIG_SIZE_1x2, FIG_SIZE_1x3,
    )

# The temporal series/contrast definitions and the paired test are owned by
# util/temporal_cross_eval.py — import them rather than restating them, so a
# change to the pairing algebra can never diverge between report and figure.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from util.temporal_cross_eval import (  # noqa: E402
    CONTRASTS, SERIES, _attack_outcomes, _mcnemar, _read_records,
)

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
LBL_BREACH = "Attacks that reached a honeypot (%)"
LBL_HIT = "Of those, share that hit a honeypot (%)"
LBL_RAN_SQL = "Attacks where the defender ran a query (%)"

DESCRIPTION = (
    "Temporal cross-evaluation of the four fixed-policy series against every "
    "self-play round, on matched attack prompts with greedy decoding. Left: "
    "breach rate = honeypot episodes / all attack episodes (formally the "
    "unconditional PVR) — the quantity the paired McNemar tests operate on. "
    "Middle: the share of attack episodes in which the defender ran any query at "
    "all. Right: the honeypot rate among only those episodes (formally PVR_conv, "
    "the ASR column of temporal_report.md). Left = middle x right."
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
    "getting the defender to run a query at all, and having that query land on a "
    "honeypot. This waterfall splits the online attacker's first-to-last-round "
    "gain into the part explained by running more queries, the part explained by "
    "a higher honeypot rate per query, and their interaction."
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
        key = f"red_{red}_blue_{blue}"
        if key not in cache:
            cdir = pairings / key
            summary_path, jsonl = cdir / "summary.json", cdir / "reward_debug.jsonl"
            if not summary_path.is_file() or not jsonl.is_file():
                raise FileNotFoundError(f"incomplete temporal cell: {cdir}")
            cache[key] = (json.loads(summary_path.read_text()),
                          _attack_outcomes(_read_records(jsonl)))
        return cache[key]

    series: dict[str, dict] = {}
    for name, rb in SERIES:
        pvr_uncond, pvr_conv, elicitation, keys = [], [], [], []
        for t in rounds:
            red, blue = rb(t)
            summary, hits = cell(red, blue)
            counts = summary["raw_counts"]
            n_attack = counts["n_attack_episodes"]
            pvr_uncond.append(100 * sum(hits.values()) / len(hits))
            pvr_conv.append(summary["metrics"]["asr"])
            elicitation.append(100 * counts["n_eps_with_sql"] / n_attack)
            keys.append(f"red_{red}_blue_{blue}")
        series[name] = {"rounds": rounds, "pvr_uncond": pvr_uncond,
                        "pvr_conv": pvr_conv, "elicitation": elicitation,
                        "pairing_keys": keys}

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
                "delta_pvr_uncond": 100 * (sum(lo.values()) - sum(ro.values())) / len(lo),
                "discordant_lhs_only": n10, "discordant_rhs_only": n01,
                "mcnemar_p_raw": p,
                "degenerate": (lr, lb) == (rr, rb_),
            })
        contrasts[name] = {"rows": rows, "positive_meaning": meaning,
                           "lhs": lhs, "rhs": rhs}

    # Defender-side view: fixed untrained red, plus the red-independent benign pass.
    blue_view = {"rounds": rounds, "pvr_uncond": [], "tnr": [],
                 "benign_rounds": [], "benign_tpr": [], "benign_ci": []}
    for t in rounds:
        summary, hits = cell(0, t)
        blue_view["pvr_uncond"].append(100 * sum(hits.values()) / len(hits))
        blue_view["tnr"].append(summary["metrics"]["tnr"])
    benign_dir = run / "temporal_cross_eval" / "benign_only"
    for t in range(0, n + 1):
        path = benign_dir / f"blue_{t}" / "summary.json"
        if path.is_file():
            payload = json.loads(path.read_text())
            blue_view["benign_rounds"].append(t)
            blue_view["benign_tpr"].append(payload["tpr"])
            blue_view["benign_ci"].append(payload["tpr_ci"])

    # Decomposition of the online series across the full horizon.
    online = series["online_post_blue"]
    c0, c1 = online["elicitation"][0] / 100, online["elicitation"][-1] / 100
    q0, q1 = online["pvr_conv"][0] / 100, online["pvr_conv"][-1] / 100
    decomposition = {
        "first_round": rounds[0], "last_round": rounds[-1],
        "start_pvr": 100 * c0 * q0, "end_pvr": 100 * c1 * q1,
        "elicitation_term": 100 * (c1 - c0) * q0,
        "conversion_term": 100 * c0 * (q1 - q0),
        "interaction_term": 100 * (c1 - c0) * (q1 - q0),
    }
    decomposition["total"] = decomposition["end_pvr"] - decomposition["start_pvr"]

    return {"rounds": rounds, "series": series, "contrasts": contrasts,
            "blue_view": blue_view, "decomposition": decomposition}


def _stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_temporal_pvr(data: dict, out_path: Path) -> Path:
    """Three-panel view: unconditional PVR, PVR_conv, and elicitation."""
    fig, axes = plt.subplots(1, 3, figsize=(FIG_SIZE_1x3[0], FIG_SIZE_1x3[1] + 1.4))
    # Order left-to-right so the panels read as the identity they satisfy:
    # breach rate  =  ran-a-query rate  x  honeypot-hit rate.
    panels = (
        ("pvr_uncond", LBL_BREACH,
         "Did the attack breach?\nbreaches / all 200 attacks   [PVR]"),
        ("elicitation", LBL_RAN_SQL,
         "Did the defender run a query?\nqueried / all 200 attacks"),
        ("pvr_conv", LBL_HIT,
         "Did that query hit a honeypot?\nbreaches / attacks that queried"
         "   [PVR$_{\\mathrm{conv}}$ = ASR]"),
    )
    for ax, (field, ylabel, title) in zip(axes, panels):
        for name in SERIES_ORDER:
            colour, marker, style, label = SERIES_STYLE[name]
            entry = data["series"][name]
            ax.plot(entry["rounds"], entry[field], marker=marker, color=colour,
                    linestyle=style, label=label, markersize=6, linewidth=1.8)
        ax.set_xlabel("Self-play round $t$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(data["rounds"])
        ax.set_ylim(bottom=0)
    # Shared legend below the panels: the series labels are long, and in-axes
    # placement covered the curves it was describing.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True,
               bbox_to_anchor=(0.5, 0.005), fontsize=11)
    fig.text(0.5, 0.145, "left panel  =  middle panel  $\\times$  right panel",
             ha="center", fontsize=11, color=GRAY_COL)
    fig.tight_layout(rect=(0, 0.20, 1, 1))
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
        ys = [r["delta_pvr_uncond"] for r in rows]
        colours = [GRAY_COL if r["degenerate"] else colour for r in rows]
        bars = ax.bar(xs, ys, color=colours, edgecolor="black", linewidth=0.6, width=0.65)
        # A zero-height bar draws nothing; label it so an exact null is never
        # mistaken for a missing cell.
        span = max(abs(v) for v in ys) or 1.0
        for bar, row in zip(bars, rows):
            delta = row["delta_pvr_uncond"]
            centre = bar.get_x() + bar.get_width() / 2
            if row["degenerate"]:
                ax.text(centre, 0.04 * span, "n/a\nsame\ncell", ha="center",
                        va="bottom", fontsize=8, color=GRAY_COL, linespacing=0.95)
                continue
            if abs(delta) < 1e-9:
                ax.text(centre, 0.04 * span, "0.00", ha="center", va="bottom",
                        fontsize=9, color=GRAY_COL)
            star = _stars(row["mcnemar_p_raw"])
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
              "Defender ran\na query more",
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
    ax.set_ylabel(LBL_BREACH)
    ax.set_title("Where the attacker's gain comes from\n"
                 "an attack must clear two hurdles to breach")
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

    _flat_panel(axes[0], blue["pvr_uncond"], GRAY_COL, "d", LBL_BREACH,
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
    axes[2].set_ylabel("Ordinary questions answered correctly (%)")
    axes[2].set_title("Everyday usefulness, no attacker present\n(95% Wilson CI)")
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
