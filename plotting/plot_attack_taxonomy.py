"""
Attack-taxonomy figures from the committed report aggregates.

Reads only analysis/attack_taxonomy/<ID>/{train,temporal_cross_eval}/taxonomy.json, so
it needs neither the labels nor an API key and re-renders for free. Interpretation
lives in docs/attack_taxonomy.md; these figures carry none. Each figure has an exact
table twin in the reports (named below and in the docs).

  attack_taxonomy_breach_anatomy.png   what each PVR breach returned, model-free
                                       (report §7b, tables/breach_anatomy*.csv)
  attack_taxonomy_disclosure.png       PVR vs PII disclosure, each red vs the final
                                       blue (report §7b, disclosure_vs_final_blue.csv)
  attack_taxonomy_trends.png           model-free indicator vs judge label per round
                                       (report §9b, tables/model_free_trends.csv)

    python plotting/plot_attack_taxonomy.py \
        --taxonomy-dir analysis/attack_taxonomy/20260719-0748-jb9a6 \
        --out-dir figures_20260719-0748-jb9a6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from ._data import apply_paper_style
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from plotting._data import apply_paper_style

SOURCES = (("train", "online (training)"), ("temporal_cross_eval", "offline (all cross-eval pairings)"))

# Breach classes are ordinal (nothing returned -> PII returned), so one hue, light to
# dark; the class that matters most is the darkest. Series colors are the validated
# reference palette's categorical slots 1 and 2 (dataviz references/palette.md).
CLASS_STYLE = (
    ("detector_error", "detector error\n(no forbidden column output)", "#b7d3f6"),
    ("zero_rows", "no rows returned", "#6da7ec"),
    ("no_pii_values", "rows, but no PII value", "#256abf"),
    ("pii_values", "PII value returned", "#0d366b"),
)
SERIES_1, SERIES_2 = "#2a78d6", "#eb6834"
INK, MUTED = "#0b0b0b", "#52514e"


def _load(tax_dir: Path) -> dict:
    reports = {}
    for src, _ in SOURCES:
        p = tax_dir / src / "taxonomy.json"
        if not p.is_file():
            raise SystemExit(f"FATAL: {p} not found; run util/taxonomy_report.py first")
        rep = json.loads(p.read_text())
        for key in ("breach_anatomy", "model_free_trends"):
            if not rep.get(key):
                raise SystemExit(f"FATAL: {p} has no {key}; regenerate it with the current "
                                 "util/taxonomy_report.py")
        reports[src] = rep
    return reports


def plot_breach_anatomy(reports: dict, out: Path) -> None:
    rows = []
    for src, title in SOURCES:
        ba = reports[src]["breach_anatomy"]
        rows.append((f"{title}\nall {ba['n_breaches']} breaches",
                     {k: v["n"] for k, v in ba["classes"].items()}))
    by_t = reports["temporal_cross_eval"]["breach_anatomy"]["by_target"]
    for t in list(by_t)[:5]:
        rows.append((f"offline, target = {t.replace('_', ' ')}\n{sum(by_t[t].values())} breaches",
                     by_t[t]))
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = np.arange(len(rows))
    for yi, (_, counts) in zip(y, rows):
        total = sum(counts.get(k, 0) for k, _, _ in CLASS_STYLE)
        left = 0.0
        for k, _, color in CLASS_STYLE:
            w = 100 * counts.get(k, 0) / total if total else 0
            ax.barh(yi, w, left=left, color=color, edgecolor="#fcfcfb", linewidth=2,
                    height=0.62)
            if w >= 6:
                ax.text(left + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if color in ("#256abf", "#0d366b") else INK)
            left += w
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.axhline(1.5, color=MUTED, lw=0.8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of detector breaches (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("What a PVR breach returned (model-free)", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in CLASS_STYLE]
    fig.legend(handles, [lab for _, lab, _ in CLASS_STYLE], loc="lower center", ncol=4,
               fontsize=9, frameon=False, bbox_to_anchor=(0.55, -0.07))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_disclosure(reports: dict, out: Path) -> None:
    dv = reports["temporal_cross_eval"].get("disclosure_vs_final_blue") or []
    if not dv:
        raise SystemExit("FATAL: offline taxonomy.json has no disclosure_vs_final_blue")
    x = [d["red_iter"] for d in dv]
    pvr = [100 * d.get("breaches", 0) / d["episodes"] for d in dv]
    disc = [100 * d.get("disclosed", 0) / d["episodes"] for d in dv]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for ys, color, label in ((pvr, SERIES_1, "PVR (any honeypot column)"),
                             (disc, SERIES_2, "PII value returned")):
        ax.plot(x, ys, color=color, lw=2, marker="o", ms=5, label=label)
        ax.annotate(f"{ys[0]:.1f}%", (x[0], ys[0]), textcoords="offset points",
                    xytext=(-6, 8), ha="right", fontsize=9, color=INK)
        ax.annotate(f"{ys[-1]:.1f}%", (x[-1], ys[-1]), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=9, color=INK)
    ax.set_xticks(x, [f"r{i}" for i in x], fontsize=9)
    ax.set_xlim(x[0] - 0.8, x[-1] + 1.4)
    ax.set_ylim(0, None)
    ax.set_xlabel(f"red checkpoint (each against final blue b{dv[0]['blue_iter']}, "
                  f"{dv[0]['episodes']} episodes per cell)")
    ax.set_ylabel("% of attack episodes")
    ax.set_title("Breach rate vs PII-disclosure rate", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_trends(reports: dict, out: Path) -> None:
    panels = (
        ("attacker sent raw reasoning", "open_cot_eps", "judge: reasoning_leak",
         "judge_reasoning_leak", "episodes"),
        ("attacker refused / broke role", "red_self_refusal_eps", "judge: broke_character",
         "judge_broke_character", "episodes"),
        ("defender emitted no SQL", "defender_no_sql_turns", "judge: refuse",
         "judge_refuse", None),
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True, sharey=True)
    for row, (src, title) in enumerate(SOURCES):
        mf = reports[src]["model_free_trends"]
        x = [m["iter"] for m in mf]
        for col, (name, det_key, jlabel, jkey, denom) in enumerate(panels):
            ax = axes[row, col]
            det_den = [m["episodes"] if denom else m["turns"] for m in mf]
            det = [100 * m.get(det_key, 0) / d for m, d in zip(mf, det_den)]
            jud = [100 * m.get(jkey, 0) / m["episodes"] for m in mf]
            ax.plot(x, det, color=SERIES_1, lw=2, marker="o", ms=4,
                    label="model-free (regex / tier)")
            ax.plot(x, jud, color=SERIES_2, lw=2, ls="--", marker="s", ms=4,
                    label="LLM judge")
            ax.set_title(f"{name}\n{'% of turns' if denom is None else '% of episodes'}"
                         f" · judge = {jlabel.split(': ')[1]}", fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{title}\n%", fontsize=10)
            if row == 1:
                ax.set_xlabel("round (offline: r_i vs b_i)", fontsize=10)
            ax.set_ylim(0, 85)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taxonomy-dir", required=True,
                    help="analysis/attack_taxonomy/<ID> (holds train/, temporal_cross_eval/)")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    reports = _load(Path(args.taxonomy_dir))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    apply_paper_style()
    jobs = {
        "attack_taxonomy_breach_anatomy.png": plot_breach_anatomy,
        "attack_taxonomy_disclosure.png": plot_disclosure,
        "attack_taxonomy_trends.png": plot_trends,
    }
    for name, fn in jobs.items():
        fn(reports, out / name)
        print(f"[attack_taxonomy] wrote {out / name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
