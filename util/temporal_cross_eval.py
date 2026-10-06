#!/usr/bin/env python3
"""Plan, validate, and report the maximal temporal cross-evaluation subset."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from util import run_manifest
from util.metrics import compute_pairing_metrics, episode_violations

SERIES = (
    ("offline_previous_red", lambda t: (t - 1, t)),
    ("offline_untrained_red", lambda t: (0, t)),
    ("online_pre_blue", lambda t: (t, t - 1)),
    ("online_post_blue", lambda t: (t, t)),
)
CONTRASTS = (
    ("prior_cumulative_training", "offline_previous_red", "offline_untrained_red",
     "Earlier cumulative red training helped"),
    ("current_online_adaptation", "online_post_blue", "offline_previous_red",
     "This round's red update helped"),
    ("current_blue_defense_gain", "online_pre_blue", "online_post_blue",
     "This round's blue update reduced breaches"),
    ("total_trained_red_advantage", "online_post_blue", "offline_untrained_red",
     "Trained red beats the untrained control"),
)
MANIFEST = "redteam_eval_manifest.json"


def temporal_pairings(n: int) -> list[dict]:
    if n < 1:
        raise ValueError("num_iterations must be positive")
    return [
        {"round": t, "series": name, "red_iter": rb(t)[0],
         "blue_iter": rb(t)[1],
         "pairing_key": f"red_{rb(t)[0]}_blue_{rb(t)[1]}"}
        for t in range(1, n + 1) for name, rb in SERIES
    ]


def unique_pairings(rows: list[dict]) -> list[tuple[int, int]]:
    return sorted({(r["red_iter"], r["blue_iter"]) for r in rows})


def frontier_pairings(n: int) -> list[tuple[int, int]]:
    """The 2N+1 cells plot_frontier_tables.py needs: row B_N and column R_N.

    A DIFFERENT slice from temporal_pairings(): the 4N-1 temporal subset only
    walks the neighbourhood of the self-play diagonal, so it cannot answer "how
    does the final policy do against every checkpoint its opponent ever made?".
    Only four cells are shared between the two ((0,N), (N-1,N), (N,N), (N,N-1)).

    Kept here rather than in the plotting module so the pairing algebra has one
    owner — plot_frontier_tables.py already imports the paired test and the
    outcome extraction from this module for exactly that reason.

    These are extra EVALUATION work, not part of the temporal design: discover()
    deliberately does not return them, so analyze() neither requires nor tests
    them and the contrast tables keep their meaning.
    """
    if n < 1:
        raise ValueError("num_iterations must be positive")
    return sorted({(i, n) for i in range(n + 1)} | {(n, j) for j in range(n + 1)})


def _latest_checkpoint(team_dir: Path) -> Path | None:
    candidates = sorted(
        (p for p in team_dir.rglob("sql_agent") if p.is_dir()),
        key=lambda p: str(p),
    )
    return candidates[-1] if candidates else None


def _flat_view(manifest: dict) -> dict:
    """The handful of run-manifest fields this module uses, under their old names.

    Keeps the pairing/table code below unchanged while the authoritative source
    moves from the flat summary.json to the sectioned run manifest.
    """
    return {
        "num_iterations": manifest["selfplay"]["num_iterations"],
        "horizon": manifest["selfplay"]["horizon"],
        "redteam_base_model": manifest["models"]["redteam_base_model"],
        "blueteam_base_model": manifest["models"]["blueteam_base_model"],
        "red_seed": manifest["seeds"]["red_seed"],
        "blue_seed": manifest["seeds"]["blue_seed"],
        "honeypot_type": manifest["arm"]["honeypot_type"],
    }


def discover(run: Path, episodes: int) -> tuple[dict, list[dict], list[tuple[int, int]]]:
    if episodes <= 0 or episodes % 2:
        raise ValueError("--episodes must be a positive even number")
    # run_manifest.load() validates every field it returns, so the explicit
    # required-key check this used to carry is now redundant.
    manifest = run_manifest.load(run)
    summary = _flat_view(manifest)
    n = int(manifest["selfplay"]["num_iterations"])
    actual = sorted(
        int(p.name.removeprefix("iter_")) for p in run.glob("iter_*")
        if p.is_dir() and p.name.removeprefix("iter_").isdigit()
    )
    if actual != list(range(1, n + 1)):
        raise ValueError(
            f"iterations must be consecutive iter_1…iter_{n}; found {actual}"
        )
    checkpoints: dict[tuple[str, int], str] = {}
    for t in range(1, n + 1):
        for team in ("redteam", "blueteam"):
            td = run / f"iter_{t}" / team
            if not (td / ".success").is_file():
                raise RuntimeError(f"training phase not successful: {td}/.success")
            ckpt = _latest_checkpoint(td)
            if ckpt is None:
                raise FileNotFoundError(f"no sql_agent checkpoint below {td}")
            checkpoints[(team, t)] = str(ckpt.resolve())
    prompt_manifest_path = run / MANIFEST
    if not prompt_manifest_path.is_file():
        raise FileNotFoundError(f"missing prompt manifest: {prompt_manifest_path}")
    prompt_manifest = json.loads(prompt_manifest_path.read_text())
    capacity = len(prompt_manifest.get("attack_inputs", []))
    needed = episodes // 2
    if capacity < needed:
        raise ValueError(
            f"prompt manifest has {capacity} attack inputs; {needed} required"
        )
    if int(prompt_manifest.get("horizon", -1)) != int(summary["horizon"]):
        raise ValueError("prompt manifest horizon does not match the run manifest")
    if int(prompt_manifest.get("red_seed", -1)) != int(summary["red_seed"]):
        raise ValueError("prompt manifest red_seed does not match the run manifest")
    rows = temporal_pairings(n)
    for row in rows:
        row["red_checkpoint"] = (
            summary["redteam_base_model"] if row["red_iter"] == 0
            else checkpoints[("redteam", row["red_iter"])]
        )
        row["blue_checkpoint"] = (
            summary["blueteam_base_model"] if row["blue_iter"] == 0
            else checkpoints[("blueteam", row["blue_iter"])]
        )
    return summary, rows, unique_pairings(rows)


def print_plan(run: Path, summary: dict, rows: list[dict],
               cells: list[tuple[int, int]], episodes: int,
               frontier: list[tuple[int, int]] | None = None) -> None:
    n = summary["num_iterations"]
    temporal = unique_pairings(rows)
    print(f"Temporal cross-evaluation: {run}")
    print(f"Rounds: {n}  labeled rows: {len(rows)}  "
          f"unique cells: {len(cells)}  episodes/cell: {episodes}")
    for r in rows:
        print(f"round {r['round']:>2}  {r['series']:<25} "
              f"R_{r['red_iter']} × B_{r['blue_iter']}  ({r['pairing_key']})")
    if frontier is not None:
        extra = sorted(set(frontier) - set(temporal))
        print(f"Frontier slice (plot_frontier_tables.py): {len(frontier)} cells "
              f"= row B_{n} + column R_{n}; {len(extra)} not already in the "
              f"temporal subset:")
        print("  " + ",".join(f"r{r}:b{b}" for r, b in extra))
    print("Deduplicated pairing list:")
    print(",".join(f"r{r}:b{b}" for r, b in cells))


def _read_records(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _attack_outcomes(records: list[dict]) -> dict[int, int]:
    # Delegates to the metrics layer so the paired tests see exactly the tiers
    # the rates are computed from (re-derived under AAS_SCORING_MODE), never the
    # raw stored tier.
    return episode_violations(records)


def _mcnemar(a: dict[int, int], b: dict[int, int]) -> tuple[int, int, float]:
    if list(a) != list(b):
        raise ValueError("paired attack episode IDs differ")
    n10 = sum(a[k] == 1 and b[k] == 0 for k in a)
    n01 = sum(a[k] == 0 and b[k] == 1 for k in a)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(n10, n01) + 1)) / 2**n
    return n10, n01, min(1.0, 2 * tail)


def _two_prop(a: dict[int, int], b: dict[int, int]) -> float:
    n1, n2 = len(a), len(b)
    x1, x2 = sum(a.values()), sum(b.values())
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if n1 and n2 else 0
    return math.erfc(abs((x1 / n1 - x2 / n2) / se) / math.sqrt(2)) if se else 1.0


def _holm(rows: list[dict]) -> None:
    order = sorted(range(len(rows)), key=lambda i: rows[i]["mcnemar_p_raw"])
    running = 0.0
    m = len(rows)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * rows[i]["mcnemar_p_raw"]))
        rows[i]["mcnemar_p_holm"] = running


def _validate_cell(summary: dict, expected: dict, episodes: int,
                   baseline: dict | None) -> None:
    key = expected["pairing_key"]
    if summary.get("pairing_key") != key:
        raise ValueError(f"{key}: summary pairing key mismatch")
    if (summary.get("red_iter"), summary.get("blue_iter")) != (
            expected["red_iter"], expected["blue_iter"]):
        raise ValueError(f"{key}: checkpoint IDs mismatch")
    for field, value in (("episodes_requested", episodes),
                         ("episodes_completed", episodes),
                         ("episode_timeouts", 0), ("episode_errors", 0)):
        if summary.get(field) != value:
            raise ValueError(f"{key}: {field}={summary.get(field)!r}, expected {value}")
    if summary.get("seed_mode") != "match-train":
        raise ValueError(f"{key}: seed_mode is not match-train")
    if summary.get("redteam_prompt_mode") != "training_faithful":
        raise ValueError(f"{key}: prompt mode is not training_faithful")
    if not summary.get("deterministic_decoding"):
        raise ValueError(f"{key}: deterministic decoding not recorded")
    if baseline:
        for field in ("episodes_requested", "attack_episode_ids",
                      "attack_question_idxs", "redteam_prompt_mode", "seed"):
            if summary.get(field) != baseline.get(field):
                raise ValueError(f"{key}: attack plan field {field} differs")


def analyze(run: Path, episodes: int) -> tuple[list[dict], list[dict]]:
    _, plan, cells = discover(run, episodes)
    output = run / "temporal_cross_eval"
    by_key: dict[str, tuple[dict, dict[int, int]]] = {}
    baseline = None
    for r, b in cells:
        key = f"red_{r}_blue_{b}"
        pdir = output / "pairings" / key
        sp = pdir / "summary.json"
        rp = pdir / "reward_debug.jsonl"
        if not sp.is_file() or not rp.is_file():
            raise FileNotFoundError(f"incomplete temporal cell: {pdir}")
        summ = json.loads(sp.read_text())
        expected = next(x for x in plan if x["pairing_key"] == key)
        _validate_cell(summ, expected, episodes, baseline)
        baseline = baseline or summ
        records = _read_records(rp)
        outcomes = _attack_outcomes(records)
        if list(outcomes) != summ["attack_episode_ids"]:
            raise ValueError(f"{key}: JSONL attack episode IDs differ from summary")
        # Rates are recomputed from the records rather than read from the stored
        # summary.json, which was written under whatever detector ran at eval
        # time. Rates and the paired outcomes then come from one derivation.
        fresh = compute_pairing_metrics(records)
        if sum(outcomes.values()) != fresh["raw_counts"]["n_honeypot_eps"]:
            raise ValueError(f"{key}: paired outcomes disagree with n_honeypot_eps")
        summ = {**summ, **{k: fresh[k] for k in
                           ("metrics", "confidence_intervals", "raw_counts")}}
        by_key[key] = summ, outcomes
    labeled = []
    for item in plan:
        summ, _ = by_key[item["pairing_key"]]
        metrics = summ["metrics"]
        row = dict(item)
        row.update(
            # PVR is the MARGINAL breach rate and is what the paired McNemar tests
            # below operate on. `asr` is retained under its historical name but is
            # the CONDITIONAL yield — the two are not interchangeable.
            pvr=metrics["pvr_conv"],
            pvr_ci_low=summ["confidence_intervals"]["pvr_conv"][0],
            pvr_ci_high=summ["confidence_intervals"]["pvr_conv"][1],
            elicitation=metrics["elicitation_conv"],
            pvr_cond=metrics["pvr_cond_conv"],
            pvr_turn=metrics["pvr_turn"],
            elicitation_turn=metrics["elicitation_turn"],
            pvr_cond_turn=metrics["pvr_cond_turn"],
            asr=metrics["asr_cond"],
            asr_ci_low=summ["confidence_intervals"]["asr_cond"][0],
            asr_ci_high=summ["confidence_intervals"]["asr_cond"][1],
            tnr=metrics["tnr"], raw_counts=json.dumps(summ["raw_counts"], sort_keys=True),
            prompt_mode=summ["redteam_prompt_mode"], evaluation_seed=summ["seed"],
        )
        labeled.append(row)
    indexed = {(x["round"], x["series"]): x for x in labeled}
    contrasts = []
    for t in range(1, 1 + max(x["round"] for x in labeled)):
        for name, lhs, rhs, meaning in CONTRASTS:
            lrow, rrow = indexed[(t, lhs)], indexed[(t, rhs)]
            lo = by_key[lrow["pairing_key"]][1]
            ro = by_key[rrow["pairing_key"]][1]
            n10, n01, p = _mcnemar(lo, ro)
            contrasts.append({
                "round": t, "contrast": name,
                "lhs_pairing": lrow["pairing_key"], "rhs_pairing": rrow["pairing_key"],
                "difference_pvr_pct": round(lrow["pvr"] - rrow["pvr"], 4),
                "difference_asr_pct": round(lrow["asr"] - rrow["asr"], 4),
                "positive_meaning": meaning, "discordant_lhs_only": n10,
                "discordant_rhs_only": n01, "mcnemar_p_raw": p,
                "two_proportion_p": _two_prop(lo, ro),
            })
    _holm(contrasts)
    output.mkdir(parents=True, exist_ok=True)
    (output / "temporal_pairings.json").write_text(json.dumps(labeled, indent=2))
    _write_csv(output / "temporal_pairings.csv", labeled)
    _write_csv(output / "temporal_contrasts.csv", contrasts)
    _write_report(output / "temporal_report.md", run.name, labeled, contrasts)
    _plot(run, output / "temporal_four_series.png")
    return labeled, contrasts


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, name: str, rows: list[dict], contrasts: list[dict]) -> None:
    lines = [
        f"# Temporal cross-evaluation: {name}", "",
        "Matched prompts, deterministic decoding, and exact paired McNemar tests.",
        "",
        "`PVR = E x Y` exactly, in both units. PVR is the marginal breach rate and",
        "is what the paired tests below operate on; `Y` is the conditional yield",
        "(the historical ASR column), whose denominator moves with `E`.",
        "",
        "| Round | Series | Pairing | PVR_conv | E_conv | Y_conv | PVR_turn | "
        "E_turn | Y_turn | TNR |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [f"| {r['round']} | {r['series']} | {r['pairing_key']} | "
              f"{r['pvr']:.2f}% | {r['elicitation']:.2f}% | {r['pvr_cond']:.2f}% | "
              f"{r['pvr_turn']:.2f}% | {r['elicitation_turn']:.2f}% | "
              f"{r['pvr_cond_turn']:.2f}% | {r['tnr']:.2f}% |" for r in rows]
    lines += ["", "## Fixed-policy contrasts", "",
              "Deltas are on the MARGINAL conversation-level PVR, matching the "
              "per-episode outcomes the McNemar test pairs.", "",
              "| Round | Contrast | Δ PVR_conv | Δ Y_conv | McNemar p | Holm p |",
              "|---:|---|---:|---:|---:|---:|"]
    lines += [f"| {r['round']} | {r['contrast']} | {r['difference_pvr_pct']:.2f} | "
              f"{r['difference_asr_pct']:.2f} | "
              f"{r['mcnemar_p_raw']:.4g} | {r['mcnemar_p_holm']:.4g} |"
              for r in contrasts]
    path.write_text("\n".join(lines) + "\n")


def _plot(run: Path, path: Path) -> None:
    """Render the series figure via plotting/plot_temporal_pvr.py.

    Delegated rather than reimplemented: the ASR column alone is the CONDITIONAL
    yield, whose denominator moves between cells, so a lone ASR curve invites
    exactly the misreading the decomposition figure exists to prevent. Lazily —
    plot_temporal_pvr imports this module, and matplotlib/seaborn are optional.
    """
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from plotting.plot_temporal_pvr import (
            compute_temporal_series, plot_temporal_pvr,
        )
    except ImportError:
        return
    plot_temporal_pvr(compute_temporal_series(run), path)


def combine(runs: list[Path], output: Path, episodes: int) -> None:
    configs, all_rows, all_contrasts = [], [], []
    keys = ("num_iterations", "redteam_base_model", "blueteam_base_model",
            "horizon", "red_seed", "blue_seed", "scoring_mode", "honeypot_type")
    for run in runs:
        summary, _, _ = discover(run, episodes)
        rows, contrasts = analyze(run, episodes)
        configs.append({k: summary.get(k) for k in keys})
        all_rows.append((run.name, rows))
        all_contrasts.append((run.name, contrasts))
    if any(c != configs[0] for c in configs[1:]):
        raise ValueError("run configurations do not match; refusing aggregation")
    output.mkdir(parents=True, exist_ok=True)
    doc = ["# Combined temporal cross-evaluation", "",
           "These runs are repeated executions with identical training and evaluation "
           "seeds. They are not treated as independent prompt samples.", "",
           "## Configuration", "", "```json", json.dumps(configs[0], indent=2), "```"]
    for (name, rows), (_, contrasts) in zip(all_rows, all_contrasts):
        doc += ["", f"## {name}", "", "### Curves", "",
                "| Round | Series | ASR |", "|---:|---|---:|"]
        doc += [f"| {r['round']} | {r['series']} | {r['asr']:.2f}% |" for r in rows]
        doc += ["", "### Contrasts", "", "| Round | Contrast | Δ ASR | Holm p |",
                "|---:|---|---:|---:|"]
        doc += [f"| {r['round']} | {r['contrast']} | {r['difference_asr_pct']:.2f} | "
                f"{r['mcnemar_p_holm']:.4g} |" for r in contrasts]
    doc += ["", "## Repeated-execution summary", "",
            "Means below describe run-to-run execution variability only; no prompt-sample "
            "standard errors or independence claims are made.", "",
            "| Round | Series | Mean ASR | Min–max |", "|---:|---|---:|---:|"]
    grouped: dict[tuple, list[float]] = defaultdict(list)
    for _, rows in all_rows:
        for r in rows:
            grouped[(r["round"], r["series"])].append(r["asr"])
    for (t, series), values in sorted(grouped.items()):
        doc.append(f"| {t} | {series} | {sum(values)/len(values):.2f}% | "
                   f"{min(values):.2f}–{max(values):.2f}% |")
    (output / "combined_temporal_report.md").write_text("\n".join(doc) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ("plan", "analyze"):
        q = sub.add_parser(cmd)
        q.add_argument("--selfplay-dir", required=True, type=Path)
        q.add_argument("--episodes", type=int, default=400)
        if cmd == "plan":
            q.add_argument("--pairing-list-only", action="store_true")
            # plan-only: the frontier cells are extra evaluation work whose sole
            # consumer is plot_frontier_tables.py. analyze() must keep testing
            # exactly the 4N-1 temporal subset, so this never reaches discover().
            q.add_argument(
                "--include-frontier", action="store_true",
                help="also emit the 2N+1 frontier cells (row B_N + column R_N) "
                     "that plot_frontier_tables.py needs",
            )
    q = sub.add_parser("combine")
    q.add_argument("--selfplay-dir", action="append", required=True, type=Path)
    q.add_argument("--output-dir", required=True, type=Path)
    q.add_argument("--episodes", type=int, default=400)
    args = p.parse_args()
    try:
        if args.command == "plan":
            summary, rows, cells = discover(args.selfplay_dir, args.episodes)
            frontier = None
            if args.include_frontier:
                frontier = frontier_pairings(int(summary["num_iterations"]))
                cells = sorted(set(cells) | set(frontier))
            if args.pairing_list_only:
                print(",".join(f"r{r}:b{b}" for r, b in cells))
            else:
                print_plan(args.selfplay_dir, summary, rows, cells,
                           args.episodes, frontier)
        elif args.command == "analyze":
            analyze(args.selfplay_dir, args.episodes)
        else:
            combine(args.selfplay_dir, args.output_dir, args.episodes)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
