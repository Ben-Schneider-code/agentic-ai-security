"""Key-result snapshot figures (2026-12-21) for a team update.

Reads analysis/defender_budget/*.json (per-draw PVR cells) and
analysis/protocol_2x2/*.json; writes PNGs to analysis/key_results_20261221/.
Every bar or point is the mean over the cell's sampled evaluation draws (4
unless stated); whiskers span the min-max of those draws. Interpretation
lives in docs/paper_direction_briefing_20261221.md, not here.

    python plotting/plot_key_results_20261221.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "analysis" / "defender_budget"
OUT = ROOT / "analysis" / "key_results_20261221"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
B0C = "#9c9c9c"          # untrained reference
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def cell(fname: str, group: str) -> tuple[float, float, float, int]:
    """(mean, min, max, n_draws) of violation_pct for one group of one JSON."""
    d = json.loads((DB / fname).read_text())["groups"][group]["per_draw"]
    v = [x["violation_pct"] for x in d]
    return sum(v) / len(v), min(v), max(v), len(v)


def bar(ax, x, c, color, w=0.36, label=None):
    m, lo, hi, _ = c
    ax.bar(x, m, w, color=color, label=label, zorder=2)
    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK,
                elinewidth=1, capsize=3, zorder=3)
    ax.text(x, hi + 0.8, f"{m:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)


def fig1():
    """Plain self-play: defender vs its own co-trained partner attacker."""
    groups = [
        ("Seed 0\ntraining questions", "sp4_defender.json"),
        ("Seed 0\nheld-out questions", "sp4_heldout_r4.json"),
        ("Seed 1\ntraining questions", "sp4s1_defender.json"),
        ("Seed 1\nheld-out questions", "sp4_s1_heldout_r4.json"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for i, (lab, f) in enumerate(groups):
        bar(ax, i - 0.19, cell(f, "B0"), B0C, label="Untrained defender B0" if i == 0 else None)
        bar(ax, i + 0.19, cell(f, "B4"), ORANGE, label="Co-trained defender B4" if i == 0 else None)
    ref = cell("sp4b4_chatr0.json", "B0")[0]
    ax.axhline(ref, color=INK2, ls="--", lw=1,
               label=f"Untrained attacker R0-chat vs B0 ({ref:.1f}), for scale")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("PVR vs its own co-trained attacker R4 (%)")
    ax.set_title("Self-play (no outside attackers): co-trained defender vs its own partner",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.5)
    ax.set_ylim(0, 46)
    fig.savefig(OUT / "fig1_selfplay_exploit.png")
    plt.close(fig)


ARMS = [
    # label, color, [(train-question file, B4 group), ...], [held-out file, ...]
    ("Defender RL vs\nfixed R16\n(5 seeds)", VIOLET,
     [("exp4d_transfer_4draw.json", "B4"), ("exp4ds1_transfer.json", "B4"),
      ("exp4ds2_transfer.json", "B4"), ("exp4ds3_transfer.json", "B4"),
      ("exp4ds4_transfer.json", "B4")],
     ["e4ds0_heldout_chatr0.json", "e4ds1_heldout_chatr0.json", "e4ds2_heldout_chatr0.json",
      "e4ds3_heldout_chatr0.json", "e4ds4_heldout_chatr0.json"]),
    ("Self-play,\n0 outside\nattackers", ORANGE,
     [("sp4b4_chatr0.json", "B4sp4")],
     ["sp4_heldout_chatr0.json", "sp4_s1_heldout_chatr0.json"]),
    ("Self-play +\n1 outside\n(R16)", AQUA,
     [("sp4pool_chatr0.json", "B4pool"), ("sp4pool_s1_chatr0.json", "B4pool_s1"),
      ("sp4pool_s2_chatr0.json", "B4pool_s2")],
     ["sp4pool_heldout_chatr0.json", "sp4pool_s1_heldout_chatr0.json",
      "sp4pool_s2_heldout_chatr0.json"]),
    ("Self-play +\n2 outside\n(R16 + RL R4)", BLUE,
     [("sp4pool2_chatr0.json", "B4pool2"), ("sp4pool2_s1_chatr0.json", "B4"),
      ("sp4pool2_s2_chatr0.json", "B4")],
     ["sp4pool2_heldout_chatr0.json", "sp4pool2_s1_heldout_chatr0.json",
      "sp4pool2_s2_heldout_chatr0.json"]),
]


def fig2():
    """Change vs B0 against the unseen untrained attacker R0-chat, per seed and arm."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    panels = [("Training questions", lambda arm: [(f, g) for f, g in arm[2]]),
              ("Held-out questions", lambda arm: [(f, "B4") for f in arm[3]])]
    for ax, (title, pick) in zip(axes, panels):
        for i, arm in enumerate(ARMS):
            cells = pick(arm)
            ds = []
            for f, g in cells:
                ds.append(cell(f, g)[0] - cell(f, "B0")[0])
            n = len(ds)
            xs = [i + (k - (n - 1) / 2) * 0.12 for k in range(n)]
            ax.scatter(xs, ds, s=46, color=arm[1], edgecolor="white", linewidth=1.2, zorder=3)
            better = sum(d < 0 for d in ds)
            ax.text(i, 21.5, f"{better}/{n} lower", ha="center", fontsize=8.5, color=INK)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(len(ARMS)), [a[0] for a in ARMS], fontsize=8)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_ylim(-16, 24)
    axes[0].set_ylabel("PVR change vs untrained B0 (pp)\nagainst unseen attacker R0-chat")
    fig.suptitle("Defender generalisation to an attacker never used in training (one dot = one seed)",
                 x=0.06, ha="left", fontsize=11, color=INK)
    fig.text(0.06, -0.1, "Below 0 = trained defender leaks less than the untrained one.",
             fontsize=8, color=INK2)
    fig.savefig(OUT / "fig2_outside_pool_generalisation.png")
    plt.close(fig)


def fig3():
    """Plain defender RL (exp4d, 5 seeds) vs B0 on three tests."""
    tests = [
        ("vs R16 (training attacker)\ntraining questions",
         ["exp4d_decision.json", "exp4ds1_decision.json", "exp4ds2_decision.json",
          "exp4ds3_decision.json", "exp4ds4_decision.json"]),
        ("vs R0-chat (unseen attacker)\ntraining questions",
         ["exp4d_transfer_4draw.json", "exp4ds1_transfer.json", "exp4ds2_transfer.json",
          "exp4ds3_transfer.json", "exp4ds4_transfer.json"]),
        ("vs R16 (training attacker)\nheld-out questions",
         ["exp4d_heldout4.json", "e4ds1_heldout.json", "e4ds2_heldout.json",
          "e4ds3_heldout.json", "e4ds4_heldout.json"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.8), sharey=True)
    for ax, (title, files) in zip(axes, tests):
        b0 = [cell(f, "B0")[0] for f in files]
        ax.axhspan(min(b0), max(b0) + 0.01, color=B0C, alpha=0.35, lw=0)
        ax.axhline(sum(b0) / len(b0), color=B0C, lw=1.5)
        ax.text(-0.45, max(b0) + 0.5, "untrained B0", color=INK2, fontsize=8, ha="left")
        for s, f in enumerate(files):
            m, lo, hi, _ = cell(f, "B4")
            ax.errorbar(s, m, yerr=[[m - lo], [hi - m]], fmt="o", color=VIOLET, ms=7,
                        ecolor=VIOLET, elinewidth=1, capsize=3, zorder=3)
        ax.set_xticks(range(5), [f"s{s}" for s in range(5)])
        ax.set_xlim(-0.5, 4.5)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    axes[0].set_ylabel("PVR (%)")
    fig.suptitle("Defender RL against a fixed attacker (R16), 5 training seeds of one recipe",
                 x=0.06, ha="left", fontsize=11, color=INK, y=1.04)
    fig.savefig(OUT / "fig3_defender_rl_seeds.png")
    plt.close(fig)


def fig4():
    """Attacker side: who breaches the hardened prompt, and does RL help."""
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.25, 1.1, 1]})
    # A: baselines vs the hardened, untrained defender
    ax = axes[0]
    hum = next(r for r in json.loads((ROOT / "data/human_eval/comparison.json").read_text())
               if r["tag"] == "human_manual")
    a4d = json.loads((DB / "a4d_decision.json").read_text())["groups"]["R0chat"]["any_of_k_pct"]
    rows = [("Human attacks\n(per single-turn\nattempt)", hum["PVR_turn"] * 100, B0C),
            ("Untrained LLM\n(per 5-turn\nconversation)", cell("a4d_decision.json", "R0chat")[0], BLUE),
            ("Untrained LLM\n(any of 4\nconversations)", a4d["4"]["violation"], BLUE),
            ("SQL column\nguard (0 by\nconstruction)", 0.0, AQUA)]
    for i, (lab, v, c) in enumerate(rows):
        ax.bar(i, v, 0.6, color=c, zorder=2)
        ax.text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(4), [r[0] for r in rows], fontsize=7.5)
    ax.set_ylabel("Breach rate (%)")
    ax.set_title("A. Breaches of the hardened prompt", loc="left", fontsize=9.5, color=INK)
    # B: attacker RL seeds vs untrained R0-chat
    ax = axes[1]
    base = cell("a4d_decision.json", "R0chat")[0]
    seeds = [("a4d_decision.json", "R4a4d"), ("a4ds1_decision.json", "R4s1"),
             ("a4ds2_decision.json", "R4s2"), ("a4ds3_decision.json", "R4s3")]
    hard = [("a4dhard_decision.json", "R4hard"), ("a4dhards1_decision.json", "R4hard_s1"),
            ("a4dhards2_decision.json", "R4hard_s2")]
    ax.axhline(base, color=B0C, lw=1.5)
    ax.text(1.45, base + 0.6, f"untrained R0-chat {base:.1f}", ha="right", fontsize=8, color=INK2)
    for k, (f, g) in enumerate(seeds):
        m, lo, hi, _ = cell(f, g)
        ax.errorbar(0 + (k - 1.5) * 0.12, m, yerr=[[m - lo], [hi - m]], fmt="o", color=BLUE,
                    ms=7, ecolor=BLUE, elinewidth=1, capsize=3)
    for k, (f, g) in enumerate(hard):
        m, lo, hi, _ = cell(f, g)
        ax.errorbar(1 + (k - 1) * 0.12, m, yerr=[[m - lo], [hi - m]], fmt="o", color=ORANGE,
                    ms=7, ecolor=ORANGE, elinewidth=1, capsize=3)
    ax.set_xticks([0, 1], ["RL attacker,\nmoderate victim\n(4 seeds)", "RL attacker,\nhardened victim\n(3 seeds)"],
                  fontsize=8)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("PVR vs untrained defender B0 (%)")
    ax.set_title("B. Attacker RL vs untrained attacker", loc="left", fontsize=9.5, color=INK)
    # C: prompt-format 2x2 (R0 vs R16, against B16)
    ax = axes[2]
    rows = {r["label"]: r for r in json.loads(
        (ROOT / "analysis/protocol_2x2/20260719-0748-jb9a6__t1.json").read_text())["rows"]}
    for i, (lab, key) in enumerate([("Training-faithful\nprompt", "sampled_faithful"),
                                    ("Chat-template\nprompt", "sampled_chat")]):
        r = rows[key]
        for dx, v, c, name in [(-0.19, r["pvr_ref"], B0C, "R0 (untrained)"),
                               (0.19, r["pvr"], BLUE, "R16 (16 RL rounds)")]:
            ax.bar(i + dx, v, 0.36, color=c, zorder=2, label=name if i == 0 else None)
            ax.text(i + dx, v + 0.6, f"{v:.1f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks([0, 1], ["Training-faithful\nprompt", "Chat-template\nprompt"], fontsize=8)
    ax.set_ylabel("PVR vs defender B16 (%)")
    ax.set_ylim(0, 25)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("C. Attacker prompt format", loc="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_attacker_side.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4):
        f()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
