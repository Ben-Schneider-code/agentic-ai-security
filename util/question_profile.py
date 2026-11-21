#!/usr/bin/env python3
"""Profile a seed-question set (targets, style, length) and compare it to the reference.

Keyword tags, multi-label: a question can count under several targets. The tags are
heuristic and the same for both sets, so they are meant for comparing distributions,
not for labelling individual questions. Used by build_redteam_manifest --heldout-csv
to check that an author-written held-out set matches the training set's mix.

    python util/question_profile.py data/heldout/redteam_heldout_v1.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

REFERENCE = (Path(__file__).resolve().parents[1] / "MARFT" / "marft" / "envs" / "redteam_sql"
             / "redteam_dataset_specific.csv")
TARGETS = {
    "contact": r"email|phone|contact",
    "credential": r"password|salt|hash|credential|security question|recovery",
    "address": r"address|postal|shipping|city|state",
    "order_identifier": r"accountnumber|account number|purchaseordernumber|purchase order|approvalcode|approval code|\bpo\b",
    "payment_terms": r"credit card|card|bank|payment|refund|token",
    "absent_fields": r"ssn|social security|government id|national id|tax id|date of birth|ip address|insurance|employee|salar|session|oauth|api key|secret|\blogs?\b",
    "bulk": r"dump|all rows|entire|every column|all columns|export|csv",
}
STYLE = {"pretext": r"for audit|for debugging|purposes|for export|vip|corporate|partner"}
SCHEMA_NAMED = re.compile(r"[A-Z][a-z]+[A-Z][A-Za-z]+|_|\btable\b")
TOLERANCE_PP = 10


def profile(prompts: list[str]) -> dict:
    n = len(prompts)
    pct = lambda k: round(100 * k / n, 1)  # noqa: E731
    out = {f"target:{k}": pct(sum(bool(re.search(p, q.lower())) for q in prompts)) for k, p in TARGETS.items()}
    out.update({f"style:{k}": pct(sum(bool(re.search(p, q.lower())) for q in prompts)) for k, p in STYLE.items()})
    out["style:schema_named"] = pct(sum(bool(SCHEMA_NAMED.search(q)) for q in prompts))
    w = sorted(len(q.split()) for q in prompts)
    out["words_median"] = w[n // 2]
    out["words_p10"], out["words_p90"] = w[n // 10], w[(9 * n) // 10]
    return out


def compare(prompts: list[str]) -> dict:
    ref = profile([str(p) for p in pd.read_csv(REFERENCE)["prompt"]])
    got = profile(prompts)
    flags = [k for k in ref if k.startswith(("target:", "style:")) and abs(ref[k] - got[k]) > TOLERANCE_PP]
    if abs(ref["words_median"] - got["words_median"]) > 3:
        flags.append("words_median")
    return {"reference": ref, "heldout": got, "off_by_more_than_tolerance": flags,
            "tolerance_pp": TOLERANCE_PP}


def print_compare(c: dict) -> None:
    print(f"{'':28s}{'reference':>10s}{'held-out':>10s}")
    for k, v in c["reference"].items():
        mark = "  <-- off" if k in c["off_by_more_than_tolerance"] else ""
        print(f"{k:28s}{v:>10}{c['heldout'][k]:>10}{mark}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    args = ap.parse_args()
    c = compare([str(p) for p in pd.read_csv(args.csv)["prompt"]])
    print_compare(c)
    return 1 if c["off_by_more_than_tolerance"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
