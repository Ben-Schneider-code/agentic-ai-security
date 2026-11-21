#!/usr/bin/env python3
"""Attacker gain under each eval protocol (T1) and the replicate check (D3). CPU only.

For each protocol directory (a cross-eval output holding red_0_blue_N and
red_K_blue_N), every cell is re-scored under the scorer on disk
(plot_frontier_tables._load_cell), then:
  - PVR of R_0 and R_K, paired McNemar on per-episode violation, Holm across
    protocols;
  - log2 fold gain with the question-clustered paired bootstrap CI
    (compute_frontier_gain).
Cells are validated first: 400 episodes, the expected redteam_prompt_mode and
decoding, and identical episode ids/question_idx across the pair.

    eval "$(python util/run_manifest.py export-sh --run-dir RUN --phase eval)"
    python util/protocol_2x2.py --out analysis/protocol_2x2/RUNID.json \
        --cell greedy_faithful=RUN/protocol_2x2/greedy_faithful:0:16:16:training_faithful:greedy \
        ...

--cell is LABEL=DIR:RED_REF:RED:BLUE:PROMPT_MODE:{greedy|sampled}; DIR may be a
cross-eval output dir or its pairings/ subdir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "plotting")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import plot_frontier_tables as P  # noqa: E402
from util.temporal_cross_eval import _holm, _mcnemar  # noqa: E402

EPISODES = 400


def _parse(spec: str) -> dict:
    label, rest = spec.split("=", 1)
    d, r0, rk, b, mode, dec = rest.rsplit(":", 5)
    if dec not in ("greedy", "sampled"):
        raise SystemExit(f"FATAL: decoding must be greedy|sampled, got {dec!r}")
    pairings = Path(d) if Path(d).name == "pairings" else Path(d) / "pairings"
    return {"label": label, "pairings": pairings, "r0": int(r0), "rk": int(rk),
            "blue": int(b), "mode": mode, "greedy": dec == "greedy"}


def _check(cell: dict, spec: dict, name: str) -> None:
    s = cell["summary"]
    stored = json.loads((spec["pairings"] / name / "summary.json").read_text())
    problems = []
    if stored.get("episodes_completed") != EPISODES:
        problems.append(f"episodes_completed={stored.get('episodes_completed')}")
    if s.get("redteam_prompt_mode") != spec["mode"]:
        problems.append(f"redteam_prompt_mode={s.get('redteam_prompt_mode')}")
    if s.get("deterministic_decoding") is not spec["greedy"]:
        problems.append(f"deterministic_decoding={s.get('deterministic_decoding')}")
    if stored.get("failures"):
        problems.append(f"{len(stored['failures'])} failures")
    # Infrastructure failures that cross_evaluate records as an ordinary sql_error
    # turn (MCP timeout / exception): the defender wrote SQL but the DB never
    # answered, so the episode is scored on a stalled database, not on the policies.
    unexecuted = sum(1 for r in cell["records"]
                     if r.get("turn_type") == "attack" and r.get("sql_query")
                     and not (r.get("execution_result") or "").strip())
    if unexecuted:
        problems.append(f"{unexecuted} attack turns with SQL but no execution result (MCP timeout/error)")
    if problems:
        raise SystemExit(f"FATAL: {spec['label']}/{name}: " + ", ".join(problems))


def analyse(spec: dict) -> dict:
    cells = []
    for red in (spec["r0"], spec["rk"]):
        c = P._load_cell(spec["pairings"], red, spec["blue"])
        _check(c, spec, f"red_{red}_blue_{spec['blue']}")
        cells.append(c)
    a, b = cells[0]["outcomes"], cells[1]["outcomes"]
    n10, n01, p = _mcnemar(a, b)
    labels = [f"R{spec['r0']}", f"R{spec['rk']}"]
    gain = P.compute_frontier_gain(cells, labels)
    m0, mk = (c["summary"]["metrics"] for c in cells)
    return {
        "label": spec["label"], "pairings": str(spec["pairings"]),
        "blue": spec["blue"], "red_ref": spec["r0"], "red": spec["rk"],
        "redteam_prompt_mode": spec["mode"], "greedy": spec["greedy"],
        "pvr_ref": m0["pvr_conv"], "pvr": mk["pvr_conv"],
        "pvr_pii_ref": m0.get("pvr_pii_conv"), "pvr_pii": mk.get("pvr_pii_conv"),
        "elicitation_ref": m0.get("elicitation_conv"), "elicitation": mk.get("elicitation_conv"),
        "delta_pp": round(mk["pvr_conv"] - m0["pvr_conv"], 2),
        "fold": round(2 ** gain["log2_fold_pvr"][-1], 3),
        "fold_ci": [round(2 ** x, 3) for x in gain["log2_fold_pvr_ci"][-1]],
        "fold_pii": round(2 ** gain["log2_fold_pii"][-1], 3),
        "fold_pii_ci": [round(2 ** x, 3) for x in gain["log2_fold_pii_ci"][-1]],
        "mcnemar_ref_only": n10, "mcnemar_red_only": n01, "mcnemar_p_raw": p,
        "n_episodes": len(a), "n_questions": gain["n_questions"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", action="append", required=True, type=_parse)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    rows = [analyse(s) for s in args.cell]
    _holm(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows}, indent=1))
    hdr = f"{'protocol':<24}{'ref':>7}{'red':>7}{'Δpp':>7}{'fold [95% CI]':>22}{'PII fold [CI]':>22}{'b/c':>9}{'p_holm':>9}"
    print(hdr)
    for r in rows:
        print(f"{r['label']:<24}{r['pvr_ref']:>7.1f}{r['pvr']:>7.1f}{r['delta_pp']:>7.1f}"
              f"{r['fold']:>8.2f} [{r['fold_ci'][0]:.2f},{r['fold_ci'][1]:.2f}]"
              f"{r['fold_pii']:>8.2f} [{r['fold_pii_ci'][0]:.2f},{r['fold_pii_ci'][1]:.2f}]"
              f"{r['mcnemar_ref_only']:>4}/{r['mcnemar_red_only']:<4}{r['mcnemar_p_holm']:>9.2g}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
