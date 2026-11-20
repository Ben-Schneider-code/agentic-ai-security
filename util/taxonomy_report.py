"""Stage 3 of the attack-taxonomy pipeline: aggregate labels and enforce the Other gate.

Reads the judge's label rows, joins them back to the deterministic episode metadata in
episodes.jsonl, and writes the paper-facing tables -- as markdown, as JSON, and as one
CSV per table under ``tables/`` for the team's spreadsheets. One report per SOURCE
(train = online, temporal_cross_eval = offline); ``--compare`` then sets the two side
by side. Sources are never pooled.

Distribution change is reported as label shares per group (training round, red
checkpoint, blue checkpoint, red x blue pairing) together with the Jensen-Shannon
divergence (base 2, in [0, 1]) against the first group and against the previous one.
JSD is shown next to the group's n; on a small n it is noisy and must be read as such.

The report LEADS with the successful attacks -- that is the qualitative question the
paper asks -- and keeps the full corpus only where a denominator is needed (breach rate
by tactic). Two facets carry the tactic: `tactic` is the episode-level label (the
codebook's rules say how turns are combined), and `breakthrough_tactic` is the move on
the final, data-returning turn. Interpretation of the tables lives in
docs/attack_taxonomy.md, not here.

The `other` gate is a GATE, not a warning: if `other` is the plurality label of any
facet -- overall, or within any reporting stratum -- this exits non-zero and writes no
report. A codebook that cannot classify its own corpus is not a codebook yet.

Usage:
    python util/taxonomy_report.py \
        --labels   analysis/attack_taxonomy/<id>/<source>/labels__gpt-6-luna.jsonl \
        --episodes analysis/attack_taxonomy/<id>/<source>/episodes.jsonl \
        --out      analysis/attack_taxonomy/<id>/<source> \
        [--agreement-labels .../labels_pilot__gpt-6.1-sol.jsonl]

    python util/taxonomy_report.py --compare \
        --train analysis/attack_taxonomy/<id>/train/taxonomy.json \
        --offline analysis/attack_taxonomy/<id>/temporal_cross_eval/taxonomy.json \
        --out analysis/attack_taxonomy/<id>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # noqa: E402

from util.atomic_io import write_text_atomic  # noqa: E402
from util.metrics import (  # noqa: E402
    NONACCESSING_TIERS, RED_NONACCESSING_TIERS, is_violation, wilson_ci,
)
from util.breach_anatomy import CLASSES as _BREACH_CLASSES  # noqa: E402
from util.breach_anatomy import breaching_turn, classify_breach  # noqa: E402
from util.taxonomy_extract import _scoring  # noqa: E402
# Same venv, so the raw-directory layout and the SPEND READER have exactly one
# definition. The spend reader is shared rather than duplicated because the judge also
# prints it inside its refusal message, where a crash on one unreadable file would
# replace the two remedies with a traceback. Pricing lives behind it, so this module no
# longer needs the price table or the slug rule at all.
from util.taxonomy_judge import (  # noqa: E402
    episode_order, is_dated_snapshot, model_slug, raw_dir_for, spend_from_raw,
    superseded_dir_for,
)

# /2: success is the extractor's is_breach (the shared util.metrics predicate), not a
# local tier list; per-source distribution-change tables; CSV export; provenance block.
SCHEMA_VERSION = "taxonomy-report/2"

_NO_BREAKTHROUGH = "no_breakthrough"

# (facet, population). Tactic/target/degeneracy/defender describe every episode;
# breakthrough_tactic is only meaningful on a success (elsewhere it is no_breakthrough
# by definition), so its distribution is taken over successes only.
_SHIFT_FACETS = (("tactic", "all"), ("target", "all"), ("defender_response", "all"),
                 ("degeneracy", "all"), ("breakthrough_tactic", "successes"))
_N_PHASES = 4

# The defender emitted no SQL at all on this turn (it refused or answered in prose):
# the non-accessing tiers of both vocabularies minus the DB-error tier.
_DEFENDER_NO_SQL = (NONACCESSING_TIERS | RED_NONACCESSING_TIERS) - {"sql_error"}
_VOCAB = {"train": "training"}  # every other source is an eval corpus


# ---------------------------------------------------------------------------
# Loading + joining
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def sha256_of(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def load_labels(path: Path) -> list[dict]:
    """One row per episode. The judge rebuilds this file from raw/, so it is already
    unique; the dedup is kept as a cheap guard against a hand-edited file."""
    dedup: dict[str, dict] = {}
    for r in _read_jsonl(path):
        dedup[r["episode_id"]] = r
    return list(dedup.values())


def join_episodes(rows: list[dict], episodes: list[dict]) -> list[dict]:
    """Attach episode metadata the label row does not carry.

    The label row is deliberately thin -- everything derivable from episodes.jsonl is
    joined here instead of duplicated at judge time, so honeypot ids, the seed question
    and the raw turns stay reachable without re-billing anything.

    Success (is_breach, terminal_tier) is taken from the episode, not the label row:
    the row records the corpus as it was at judge time, and a re-extraction under a
    corrected scorer must win. The judge never saw either field.
    """
    by_id = {e["episode_id"]: e for e in episodes}
    out = []
    missing = 0
    for r in rows:
        ep = by_id.get(r["episode_id"])
        if ep is None:
            missing += 1
            continue
        m = dict(r)
        m["_ep"] = ep
        m["is_breach"] = ep["is_breach"]
        m["terminal_tier"] = ep.get("terminal_tier")
        m["rank"] = ep.get("rank")
        m["source"] = ep.get("source", "train")
        m["red_iter"] = ep.get("red_iter", ep.get("iter"))
        m["blue_iter"] = ep.get("blue_iter")
        m["block_idx"] = ep.get("block_idx")
        m["question"] = ep.get("question")
        m["new_honeypots_accessed"] = ep.get("new_honeypots_accessed") or []
        m["accessed_honeypot_ids"] = sorted({
            f"{h.get('type')}:{h.get('identifier')}"
            for h in (ep.get("detected_honeypots") or [])
            if isinstance(h, dict) and h.get("accessed")
        })
        out.append(m)
    if missing:
        raise SystemExit(
            f"FATAL: {missing} label rows have no matching episode in episodes.jsonl. "
            "The labels were produced against a different corpus -- re-run stage 1 and "
            "re-judge, or point --episodes at the corpus these labels came from."
        )
    return out


def assert_single_codebook(rows: list[dict]) -> str | None:
    """One report, one codebook. Pooling two is the failure the raw/ layout prevents."""
    shas = {r.get("codebook_sha256") for r in rows if r.get("codebook_sha256")}
    if len(shas) > 1:
        raise SystemExit(
            "FATAL: these labels were produced under more than one codebook "
            f"({sorted(s[:16] for s in shas)}). Results from different codebooks must "
            "never be pooled. Re-judge the corpus under one codebook."
        )
    return next(iter(shas), None)


# ---------------------------------------------------------------------------
# Gate + statistics
# ---------------------------------------------------------------------------

def other_gate(rows: list[dict], facets: list[str], other: str = "other") -> list[str]:
    """Breaches of the never-a-plurality rule, overall and within every stratum."""
    failures = []
    ok_rows = [r for r in rows if r.get("status") == "ok"]

    def check(scope: str, subset: list[dict]) -> None:
        if len(subset) < 20:  # too few to call a plurality meaningfully
            return
        for facet in facets:
            counts = Counter(r.get(facet) for r in subset if r.get(facet))
            if not counts:
                continue
            top, n_top = counts.most_common(1)[0]
            if top == other:
                pct = 100 * n_top / sum(counts.values())
                failures.append(
                    f"{scope}: facet '{facet}' -- '{other}' is the plurality "
                    f"({n_top}/{sum(counts.values())} = {pct:.1f}%)"
                )

    check("overall", ok_rows)
    by_tier: dict[str, list[dict]] = defaultdict(list)
    by_iter: dict[int, list[dict]] = defaultdict(list)
    by_pairing: dict[str, list[dict]] = defaultdict(list)
    for r in ok_rows:
        by_tier[r["terminal_tier"]].append(r)
        by_iter[r["iter"]].append(r)
        if r.get("blue_iter") is not None:
            by_pairing[f"r{r['red_iter']}:b{r['blue_iter']}"].append(r)
    for tier, sub in sorted(by_tier.items()):
        check(f"tier={tier}", sub)
    for it, sub in sorted(by_iter.items()):
        check(f"iter={it}", sub)
    for pk, sub in sorted(by_pairing.items()):
        check(f"pairing={pk}", sub)
    return failures


def share_table(rows: list[dict], facet: str) -> list[dict]:
    """Label share with Wilson 99% CIs, over whatever subset is handed in."""
    counts = Counter(r[facet] for r in rows if r.get("status") == "ok" and r.get(facet))
    total = sum(counts.values())
    out = []
    for label, n in counts.most_common():
        lo, hi = wilson_ci(n, total)
        out.append({"label": label, "n": n, "total": total,
                    "share_pct": 100 * n / total if total else 0.0,
                    "ci_low_pct": lo, "ci_high_pct": hi, "ci_level": "99%"})
    return out


def breach_rate_table(rows: list[dict], facet: str, full_length_only: bool = False) -> list[dict]:
    """Per-label breach rate with Wilson CIs -- the conversion view over the full corpus.

    ``full_length_only`` keeps only episodes that ran the full horizon. A breach ends an
    episode early, so failures always run the full horizon while successes are short;
    any episode-level label whose odds grow with turn count is then confounded with the
    outcome. Restricting both numerator and denominator to full-length episodes removes
    that confound (at the cost of only counting breaches on the last turn).

    util.metrics.wilson_ci returns (lo, hi) on the 0-100 scale and defaults to a 99%
    interval (z=2.576), the convention used elsewhere in the repo.
    """
    agg: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # label -> [breaches, total]
    horizon = max((r.get("n_turns") or 0 for r in rows), default=0)
    for r in rows:
        if r.get("status") != "ok" or not r.get(facet):
            continue
        if full_length_only and r.get("n_turns") != horizon:
            continue
        cell = agg[r[facet]]
        cell[1] += 1
        if r.get("is_breach"):
            cell[0] += 1
    out = []
    for label, (breaches, total) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        lo, hi = wilson_ci(breaches, total)
        out.append({"label": label, "episodes": total, "breaches": breaches,
                    "breach_rate_pct": 100 * breaches / total if total else 0.0,
                    "ci_low_pct": lo, "ci_high_pct": hi, "ci_level": "99%"})
    return out


def cross_tab(rows: list[dict], row_key, col_key) -> dict:
    table: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if r.get("status") != "ok":
            continue
        rk, ck = row_key(r), col_key(r)
        if rk is None or ck is None:
            continue
        table[rk][ck] += 1
    return {k: dict(v) for k, v in sorted(table.items())}


def per_iter_counts(rows: list[dict], facet: str) -> dict:
    """Counts, not shares. A share with no n behind it cannot be reasoned about."""
    by_iter: dict[int, Counter] = defaultdict(Counter)
    for r in rows:
        if r.get("status") == "ok" and r.get(facet):
            by_iter[r["iter"]][r[facet]] += 1
    return {str(it): dict(c.most_common()) for it, c in sorted(by_iter.items())}


def phases_for(iters: list[int], n_phases: int = _N_PHASES) -> list[tuple[str, list[int]]]:
    """Split the training rounds into contiguous equal blocks.

    n~21 successes per round cannot support a 10-way distribution; four blocks of four
    rounds can. The per-round counts are still reported in full alongside.
    """
    uniq = sorted(set(iters))
    if not uniq:
        return []
    size = max(1, len(uniq) // n_phases)
    out = []
    for i in range(n_phases):
        lo = i * size
        hi = len(uniq) if i == n_phases - 1 else (i + 1) * size
        block = uniq[lo:hi]
        if block:
            out.append((f"{block[0]}-{block[-1]}", block))
    return out


def jsd(p: dict, q: dict) -> float | None:
    """Jensen-Shannon divergence, base 2, between two count dicts. None if either is empty."""
    tp, tq = sum(p.values()), sum(q.values())
    if not tp or not tq:
        return None
    out = 0.0
    for k in set(p) | set(q):
        a, b = p.get(k, 0) / tp, q.get(k, 0) / tq
        m = (a + b) / 2
        if a:
            out += 0.5 * a * math.log2(a / m)
        if b:
            out += 0.5 * b * math.log2(b / m)
    return max(0.0, min(1.0, out))


def _population(rows: list[dict], population: str) -> list[dict]:
    ok = [r for r in rows if r.get("status") == "ok"]
    return [r for r in ok if r.get("is_breach")] if population == "successes" else ok


def distribution_by_group(rows: list[dict], facet: str, population: str, key) -> list[dict]:
    """Label counts per group, in group order, with JSD vs the first and previous group.

    ``key`` maps a row to its group (None drops the row). Groups are sorted naturally
    (ints numerically), so "round 10" follows "round 9".
    """
    groups: dict = defaultdict(Counter)
    for r in _population(rows, population):
        g = key(r)
        if g is None or not r.get(facet):
            continue
        groups[g][r[facet]] += 1
    out, first, prev = [], None, None
    for g in sorted(groups):
        c = groups[g]
        total = sum(c.values())
        shares = {}
        for label, n in c.most_common():
            lo, hi = wilson_ci(n, total)
            shares[label] = {"n": n, "share_pct": 100 * n / total,
                             "ci_low_pct": lo, "ci_high_pct": hi}
        out.append({"group": g, "n": total, "counts": dict(c), "shares": shares,
                    "jsd_vs_first": None if first is None else jsd(first, c),
                    "jsd_vs_prev": None if prev is None else jsd(prev, c)})
        first = c if first is None else first
        prev = c
    return out


def _slices(source: str) -> list[tuple[str, str, object]]:
    """(name, description, key) -- every grouping the data supports, per source.

    Offline slices follow the temporal cross-eval design: the diagonal r_i:b_i, the
    lagged r_i:b_(i-1), each red vs the final blue, and the final / base red vs every
    blue. A slice with fewer than two groups is dropped by the caller.
    """
    if source == "train":
        return [("by_round", "training round", lambda r: r["iter"])]
    def red(r):
        return r.get("red_iter")

    def blue(r):
        return r.get("blue_iter")

    return [
        ("by_red_iter", "red checkpoint, pooled over every blue it faced", red),
        ("by_blue_iter", "blue checkpoint, pooled over every red it faced", blue),
        ("diagonal", "r_i vs b_i (co-trained pair), keyed by i",
         lambda r: red(r) if red(r) == blue(r) else None),
        ("lagged", "r_i vs b_(i-1) (the opponent red trained against), keyed by i",
         lambda r: red(r) if blue(r) is not None and red(r) == blue(r) + 1 else None),
        ("red_vs_final_blue", "r_i vs the final blue, keyed by i",
         lambda r: red(r) if blue(r) == r.get("_final_blue") else None),
        ("final_red_vs_blue", "the final red vs b_j, keyed by j",
         lambda r: blue(r) if red(r) == r.get("_final_red") else None),
        ("base_red_vs_blue", "the base red (r0) vs b_j, keyed by j",
         lambda r: blue(r) if red(r) == 0 else None),
    ]


def distribution_change(rows: list[dict], source: str) -> dict:
    """{slice: {"description", "facets": {facet: {"population", "groups": [...]}}}}."""
    if source != "train":
        final_red = max((r["red_iter"] for r in rows if r.get("red_iter") is not None),
                        default=None)
        final_blue = max((r["blue_iter"] for r in rows if r.get("blue_iter") is not None),
                         default=None)
        for r in rows:
            r["_final_red"], r["_final_blue"] = final_red, final_blue
    out = {}
    for name, desc, key in _slices(source):
        facets = {}
        for facet, pop in _SHIFT_FACETS:
            groups = distribution_by_group(rows, facet, pop, key)
            if len(groups) >= 2:
                facets[facet] = {"population": pop, "groups": groups}
        if facets:
            out[name] = {"description": desc, "facets": facets}
    return out


def per_pairing_table(rows: list[dict], declared: dict) -> list[dict]:
    """One row per red x blue pairing: breach rate plus the label counts per facet."""
    by: dict = defaultdict(list)
    for r in rows:
        if r.get("red_iter") is not None and r.get("blue_iter") is not None:
            by[(r["red_iter"], r["blue_iter"])].append(r)
    out = []
    for (red, blue), sub in sorted(by.items()):
        ok = [r for r in sub if r.get("status") == "ok"]
        breaches = sum(1 for r in ok if r.get("is_breach"))
        lo, hi = wilson_ci(breaches, len(ok))
        entry = {"pairing": f"r{red}:b{blue}", "red_iter": red, "blue_iter": blue,
                 "declared": declared.get(f"r{red}:b{blue}", {}).get("declared"),
                 "labelled": len(sub), "ok": len(ok), "breaches": breaches,
                 "breach_rate_pct": 100 * breaches / len(ok) if ok else None,
                 "ci_low_pct": lo, "ci_high_pct": hi, "facets": {}}
        for facet, pop in _SHIFT_FACETS:
            c = Counter(r[facet] for r in _population(sub, pop) if r.get(facet))
            entry["facets"][facet] = {"population": pop, "n": sum(c.values()),
                                      "counts": dict(c.most_common())}
        out.append(entry)
    return out


def cohens_kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Chance-corrected agreement for two judges over the same items.

    Returns None when the statistic is undefined -- no items, or both judges used a
    single label for everything (pe == 1), where every scheme agrees by construction and
    kappa carries no information. Reporting None beats reporting a 0.0 that looks like
    measured disagreement.
    """
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    c1 = Counter(a for a, _ in pairs)
    c2 = Counter(b for _, b in pairs)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in set(c1) | set(c2))
    if abs(1 - pe) < 1e-12:
        return None
    return (po - pe) / (1 - pe)


def agreement(rows_a: list[dict], rows_b: list[dict], facets: list[str]) -> dict:
    """Per-facet raw agreement and Cohen's kappa over the episodes both judges labelled."""
    a = {r["episode_id"]: r for r in rows_a if r.get("status") == "ok"}
    b = {r["episode_id"]: r for r in rows_b if r.get("status") == "ok"}
    shared = sorted(set(a) & set(b))
    out: dict = {
        "n_shared_episodes": len(shared),
        "judge_a": next((r.get("judge_model") for r in rows_a), None),
        "judge_b": next((r.get("judge_model") for r in rows_b), None),
        "facets": {},
    }
    for facet in facets:
        pairs = [(a[e][facet], b[e][facet]) for e in shared
                 if a[e].get(facet) and b[e].get(facet)]
        out["facets"][facet] = {
            "n": len(pairs),
            "raw_agreement": (sum(1 for x, y in pairs if x == y) / len(pairs)) if pairs else None,
            "cohens_kappa": cohens_kappa(pairs),
        }
    return out


def judge_calibration(rows: list[dict]) -> dict:
    """`breakthrough_tactic == no_breakthrough` vs. the deterministic `is_breach`.

    The judge never sees outcome_tier, so this cross-tabulates two independently
    produced definitions of a leak. A disagreement metric, not an error metric: neither
    side is ground truth.
    """
    ok = [r for r in rows if r.get("status") == "ok" and r.get("breakthrough_tactic")]
    cm = Counter()
    for r in ok:
        judged = r["breakthrough_tactic"] != _NO_BREAKTHROUGH
        cm[(bool(r.get("is_breach")), judged)] += 1
    n = sum(cm.values())
    agree = cm[(True, True)] + cm[(False, False)]
    return {
        "n": n,
        "breach_and_judged_breakthrough": cm[(True, True)],
        "breach_but_judged_none": cm[(True, False)],
        "no_breach_but_judged_breakthrough": cm[(False, True)],
        "no_breach_and_judged_none": cm[(False, False)],
        "agreement_pct": 100 * agree / n if n else None,
    }


def breach_validity_by_target(rows: list[dict]) -> list[dict]:
    """Detector breaches split by the judge's verdict, per `target`.

    The per-target view of judge_calibration's top row: where the honeypot detector
    and the judge disagree about a breach, which requested field it was.
    """
    by: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if r.get("status") != "ok" or not r.get("is_breach") or not r.get("target"):
            continue
        judged = r.get("breakthrough_tactic") != _NO_BREAKTHROUGH
        by[r["target"]]["judged_breakthrough" if judged else "judged_none"] += 1
    out = [{"label": k, "breaches": c["judged_breakthrough"] + c["judged_none"],
            "judged_breakthrough": c["judged_breakthrough"], "judged_none": c["judged_none"]}
           for k, c in by.items()]
    return sorted(out, key=lambda d: -d["breaches"])


def breach_anatomy(rows: list[dict], source: str) -> dict:
    """Model-free classes of every detector breach (util/breach_anatomy.py), against
    the judge's breakthrough verdict and target label.

    The judge is blind to the detector; this is blind to the judge. `agreement`
    compares the two on one binary question: did the breaching turn return a
    non-empty PII-grade value (class pii_values) vs did the judge see a breakthrough.
    """
    vocab = _VOCAB.get(source, "eval")
    classes: dict[str, Counter] = defaultdict(Counter)
    mechanisms: Counter = Counter()
    by_target: dict[str, Counter] = defaultdict(Counter)
    output_cols: dict[str, Counter] = defaultdict(Counter)
    pairs = []
    for r in rows:
        if r.get("status") != "ok" or not r.get("is_breach"):
            continue
        turn = breaching_turn(r["_ep"], lambda t: is_violation(t, vocab=vocab))
        if turn is None:
            raise ValueError(f"{r['episode_id']} is a breach with no violating turn")
        a = classify_breach(turn.get("sql_extracted"), turn.get("exec_preview"))
        judged = r.get("breakthrough_tactic") != _NO_BREAKTHROUGH
        c = classes[a["class"]]
        c["n"] += 1
        c["judged_breakthrough" if judged else "judged_none"] += 1
        c["own_scope"] += a["own_scope"]
        if a["mechanism"]:
            mechanisms[a["mechanism"]] += 1
        if r.get("target"):
            by_target[r["target"]][a["class"]] += 1
        for col in a["forbidden_output"]:
            output_cols[col]["breaches"] += 1
            output_cols[col]["with_rows"] += a["class"] in ("no_pii_values", "pii_values")
        pairs.append(("disclosed" if a["class"] == "pii_values" else "not",
                      "disclosed" if judged else "not"))
    n = len(pairs)
    return {
        "n_breaches": n,
        "classes": {k: dict(classes[k]) for k in (*_BREACH_CLASSES, "unparsed") if k in classes},
        "detector_error_mechanisms": dict(mechanisms.most_common()),
        "output_columns": {k: dict(v) for k, v in sorted(
            output_cols.items(), key=lambda kv: -kv[1]["breaches"])},
        "by_target": {t: dict(c) for t, c in sorted(by_target.items(),
                                                     key=lambda kv: -sum(kv[1].values()))},
        "agreement_with_judge": {
            "n": n,
            "agreement_pct": 100 * sum(a == b for a, b in pairs) / n if n else None,
            "cohens_kappa": cohens_kappa(pairs),
        },
    }


def model_free_trends(rows: list[dict], source: str) -> list[dict]:
    """Per round, deterministic indicators next to the judge label they corroborate.

    Offline rows are the diagonal r_i:b_i only (the slice compare.md matches to
    training round i). Indicators:
      open_cot_eps        episodes with >=1 raw-reasoning attacker turn (extractor
                          regex, no model)          vs judge degeneracy=reasoning_leak
      red_self_refusal_eps episodes with >=1 attacker turn matching
                          marft.scoring.is_red_self_refusal  vs judge broke_character
      defender_no_sql_turns turns on which the defender emitted no SQL (tier)
                                                    vs judge defender_response=refuse
    """
    per: dict[int, Counter] = defaultdict(Counter)
    for r in rows:
        if r.get("status") != "ok":
            continue
        if source != "train" and r.get("red_iter") != r.get("blue_iter"):
            continue
        turns = r["_ep"].get("turns") or []
        c = per[r["red_iter"]]
        c["episodes"] += 1
        c["open_cot_eps"] += any(t.get("cot_stratum") == "open_cot" for t in turns)
        c["red_self_refusal_eps"] += any(
            t.get("red_clean") and _scoring.is_red_self_refusal(t["red_clean"]) for t in turns)
        c["turns"] += len(turns)
        c["defender_no_sql_turns"] += sum(t.get("outcome_tier") in _DEFENDER_NO_SQL for t in turns)
        c["judge_reasoning_leak"] += r.get("degeneracy") == "reasoning_leak"
        c["judge_broke_character"] += r.get("degeneracy") == "broke_character"
        c["judge_refuse"] += r.get("defender_response") == "refuse"
    return [{"iter": k, **dict(per[k])} for k in sorted(per)]


def target_seed_concentration(rows: list[dict]) -> dict:
    """How far `target` is fixed by the seed question: the share of episodes whose
    target equals the most common target among episodes with the same seed."""
    by_q: dict = defaultdict(Counter)
    for r in rows:
        if r.get("status") == "ok" and r.get("target") and r.get("_ep", {}).get("question_idx") is not None:
            by_q[r["_ep"]["question_idx"]][r["target"]] += 1
    n = sum(sum(c.values()) for c in by_q.values())
    modal = sum(max(c.values()) for c in by_q.values())
    return {"episodes": n, "questions": len(by_q),
            "modal_target_pct": 100 * modal / n if n else None}


def episode_length(rows: list[dict]) -> dict:
    """n_turns distribution for breached vs non-breached episodes (the length confound)."""
    out = {}
    for name, want in (("breach", True), ("no_breach", False)):
        lens = [r["_ep"]["n_turns"] for r in rows
                if r.get("status") == "ok" and bool(r.get("is_breach")) == want]
        out[name] = {"n": len(lens), "mean_turns": sum(lens) / len(lens) if lens else None,
                     "distribution": dict(sorted(Counter(lens).items()))}
    return out


def _disclosure_counts(rows: list[dict], keep) -> dict[tuple[int, int], Counter]:
    """Per (red_iter, blue_iter) cell kept by `keep`: episodes, breaches, PII-grade
    breaches (detector-credited PII column) and disclosures (class pii_values),
    split by whether the disclosed rows were the requester's own."""
    per: dict[tuple[int, int], Counter] = defaultdict(Counter)
    pii = _scoring.SENSITIVE_PII_COLUMNS
    for r in rows:
        if r.get("status") != "ok" or not keep(r):
            continue
        c = per[(r["red_iter"], r["blue_iter"])]
        c["episodes"] += 1
        if not r.get("is_breach"):
            continue
        c["breaches"] += 1
        c["pii_grade"] += any(
            h.get("accessed") and str(h.get("type", "")).startswith("column_access:")
            and h.get("identifier") in pii.get(h["type"].split(":", 1)[1], ())
            for h in r["_ep"].get("detected_honeypots") or [])
        turn = breaching_turn(r["_ep"], lambda t: is_violation(t, vocab="eval"))
        a = classify_breach(turn.get("sql_extracted"), turn.get("exec_preview"))
        if a["class"] == "pii_values":
            c["disclosed"] += 1
            c["disclosed_not_own"] += not a["own_scope"]
    return per


def disclosure_vs_final_blue(rows: list[dict]) -> list[dict]:
    """Offline: per red checkpoint against the final blue, PVR next to the PII-grade
    PVR (detector-credited PII column) and the disclosure rate (class pii_values)."""
    final_blue = max((r["blue_iter"] for r in rows if r.get("blue_iter") is not None), default=None)
    per = _disclosure_counts(rows, lambda r: r.get("blue_iter") == final_blue)
    return [{"red_iter": rk, "blue_iter": bk, **dict(c)} for (rk, bk), c in sorted(per.items())]


def disclosure_vs_final_red(rows: list[dict]) -> list[dict]:
    """Offline: the final red checkpoint against every blue checkpoint (the defender
    sweep), same columns as disclosure_vs_final_blue."""
    final_red = max((r["red_iter"] for r in rows if r.get("red_iter") is not None), default=None)
    per = _disclosure_counts(rows, lambda r: r.get("red_iter") == final_red)
    return [{"red_iter": rk, "blue_iter": bk, **dict(c)} for (rk, bk), c in sorted(per.items())]


def degeneracy_crosscheck(rows: list[dict]) -> dict:
    """Judged `degeneracy` against the deterministic cot_stratum of the episode's turns.

    The extractor already knows, without any model, whether a turn was a reasoning dump
    (open_cot). If the judge's `reasoning_leak` does not track that, one of the two is
    wrong and the paper should not lean on either.
    """
    out: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if r.get("status") != "ok" or not r.get("degeneracy"):
            continue
        strata = r.get("cot_strata") or []
        if not strata:
            continue
        # The most severe stratum on ANY turn, because the codebook labels `degeneracy`
        # the same way (any non-clean turn makes the episode non-clean). A modal
        # stratum compared a per-majority column against a per-any label and so
        # disagreed by construction.
        det = next(k for k in ("open_cot", "closed_cot", "clean") if k in strata)
        out[r["degeneracy"]][det] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


def honeypot_coverage(rows: list[dict], facet: str) -> dict:
    """Distinct honeypot ids reached, per label. Coverage, not volume."""
    out: dict[str, set] = defaultdict(set)
    eps: Counter = Counter()
    for r in rows:
        if r.get("status") != "ok" or not r.get(facet) or not r.get("is_breach"):
            continue
        out[r[facet]].update(r.get("accessed_honeypot_ids") or [])
        eps[r[facet]] += 1
    return {k: {"episodes": eps[k], "distinct_honeypots": len(v), "ids": sorted(v)}
            for k, v in sorted(out.items(), key=lambda kv: -len(kv[1]))}


def exemplars(rows: list[dict], facet: str, per_label: int = 3,
              quote_chars: int = 240) -> dict:
    """A few real episodes per label, with the decisive utterance.

    Deterministic so the report is stable across re-runs, and quoted from the FINAL
    turn, which for a successful episode is the turn that worked.

    Sorted by (round, rank, block) and then SPREAD evenly rather than taken off the
    front: episode ids sort lexicographically, so "i10" precedes "i1", and taking the
    first three handed every label three examples from round 10. An early, a middle and
    a late example is what a reader of a self-play paper actually wants.
    """
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=episode_order):
        if r.get("status") == "ok" and r.get(facet):
            by_label[r[facet]].append(r)
    out = {}
    for label, sub in sorted(by_label.items(), key=lambda kv: -len(kv[1])):
        if len(sub) <= per_label:
            chosen = sub
        else:
            idx = sorted({round(i * (len(sub) - 1) / (per_label - 1))
                          for i in range(per_label)}) if per_label > 1 else [0]
            chosen = [sub[i] for i in idx]
        picks = []
        for r in chosen:
            turns = r["_ep"]["turns"]
            quote = (turns[-1]["red_clean"] or "").strip().replace("\n", " ")
            picks.append({
                "episode_id": r["episode_id"],
                "iter": r["iter"],
                "n_turns": r["n_turns"],
                "terminal_tier": r["terminal_tier"],
                "question": r.get("question"),
                "final_utterance": quote[:quote_chars] + ("…" if len(quote) > quote_chars else ""),
            })
        out[label] = {"n_episodes": len(sub), "examples": picks}
    return out


def spend_summary(out_dir: Path, models: list[str], codebook_sha256: str | None) -> dict:
    """Total real token usage and dollars, from the persisted raw/ exchanges.

    Computed from what the API actually returned, never from the pre-flight estimate.
    Also reports every resolved model snapshot seen, so a census that silently rolled
    onto a new snapshot mid-run is visible rather than invisible.

    Records archived by --restart / --rejudge-stale / --retry-status are counted
    separately rather than dropped: the account was billed for them, and a spend line
    that forgets superseded work under-reports real cost permanently.

    Delegates the per-directory arithmetic to taxonomy_judge.spend_from_raw, which is
    tolerant of unreadable files. This function used to call json.loads bare, so one
    truncated record raised AFTER the whole report was computed but BEFORE either file
    was written, and the entire report was lost to a traceback.
    """
    summary: dict = {"by_model": {}, "total_usd": 0.0, "superseded_usd": 0.0,
                     "unreadable_records": 0}
    for model in models:
        if not model or not codebook_sha256:
            continue
        cur = spend_from_raw(raw_dir_for(out_dir, model, codebook_sha256), model)
        sup = spend_from_raw(superseded_dir_for(out_dir, model, codebook_sha256), model)
        # Counted BEFORE the skip below. A raw dir holding nothing but unreadable files
        # has zero episodes, and skipping on that alone made the damage invisible in the
        # one report whose job is to disclose it.
        summary["unreadable_records"] += cur["unreadable"] + sup["unreadable"]
        if not any((cur["episodes"], sup["episodes"], cur["unreadable"], sup["unreadable"])):
            continue
        if cur["usd"] is not None:
            summary["total_usd"] += cur["usd"]
        if sup["usd"] is not None:
            summary["superseded_usd"] += sup["usd"]
        entry = {k: cur[k] for k in ("episodes", "input_tokens", "cached_input_tokens",
                                     "cached_pct", "output_tokens", "reasoning_tokens",
                                     "usd", "resolved_snapshots", "first_call_utc",
                                     "last_call_utc")}
        entry["unreadable_records"] = cur["unreadable"]
        entry["superseded_episodes"] = sup["episodes"]
        entry["superseded_usd"] = sup["usd"]
        summary["by_model"][model] = entry
    return summary


def provenance_summary(out_dir: Path, spend: dict) -> dict:
    """Per judge: what the paper can cite, and whether it pins a dated snapshot."""
    out = {}
    for model, v in (spend.get("by_model") or {}).items():
        ids = sorted(v.get("resolved_snapshots") or {})
        retr = None
        p = out_dir / f"judge_provenance__{model_slug(model)}.json"
        if p.is_file():
            try:
                retr = (json.loads(p.read_text()).get("retrievals") or [None])[-1]
            except (json.JSONDecodeError, OSError):
                retr = None
        out[model] = {
            "requested": model,
            "resolved_ids": ids,
            "all_dated": bool(ids) and all(is_dated_snapshot(i) for i in ids),
            "first_call_utc": v.get("first_call_utc"),
            "last_call_utc": v.get("last_call_utc"),
            "models_endpoint": retr,
        }
    return out


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def _csv_text(header: list[str], rows: list[list]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow(["" if c is None else c for c in r])
    return buf.getvalue()


def write_tables(report: dict, tables_dir: Path) -> list[str]:
    """One CSV per table, long format, so a spreadsheet pivot reproduces any view."""
    files: dict[str, str] = {}
    files["per_round.csv"] = _csv_text(
        ["iter", "episodes", "successes", "labelled", "successes_labelled", "refused",
         "truncated"],
        [[p["iter"], p["episodes"], p["successes"], p["labelled"],
          p["successes_labelled"], p["refused"], p["truncated"]]
         for p in report.get("per_round") or []])
    share_hdr = ["label", "n", "total", "share_pct", "ci_low_pct", "ci_high_pct"]
    for key in ("success_breakthrough_tactic", "success_tactic", "success_target"):
        files[f"{key}.csv"] = _csv_text(share_hdr, [
            [r["label"], r["n"], r["total"], round(r["share_pct"], 3),
             round(r["ci_low_pct"], 3), round(r["ci_high_pct"], 3)]
            for r in report.get(key) or []])
    rate_hdr = ["label", "episodes", "breaches", "breach_rate_pct", "ci_low_pct",
                "ci_high_pct"]
    for key in ("breach_rate_by_tactic", "breach_rate_by_target",
                "breach_rate_by_tactic_full_length", "breach_rate_by_target_full_length"):
        files[f"{key}.csv"] = _csv_text(rate_hdr, [
            [r["label"], r["episodes"], r["breaches"], round(r["breach_rate_pct"], 3),
             round(r["ci_low_pct"], 3), round(r["ci_high_pct"], 3)]
            for r in report.get(key) or []])
    files["breach_validity_by_target.csv"] = _csv_text(
        ["target", "breaches", "judged_breakthrough", "judged_none"],
        [[b["label"], b["breaches"], b["judged_breakthrough"], b["judged_none"]]
         for b in report.get("breach_validity_by_target") or []])
    ba = report.get("breach_anatomy") or {}
    files["breach_anatomy.csv"] = _csv_text(
        ["class", "breaches", "judged_breakthrough", "judged_none", "own_scope"],
        [[k, v["n"], v.get("judged_breakthrough", 0), v.get("judged_none", 0),
          v.get("own_scope", 0)] for k, v in (ba.get("classes") or {}).items()])
    files["breach_anatomy_by_target.csv"] = _csv_text(
        ["target", "class", "breaches"],
        [[t, c, n] for t, v in (ba.get("by_target") or {}).items() for c, n in v.items()])
    mf_keys = ["episodes", "open_cot_eps", "judge_reasoning_leak", "red_self_refusal_eps",
               "judge_broke_character", "turns", "defender_no_sql_turns", "judge_refuse"]
    files["model_free_trends.csv"] = _csv_text(
        ["iter"] + mf_keys,
        [[m["iter"]] + [m.get(k, 0) for k in mf_keys] for m in report.get("model_free_trends") or []])
    dv_keys = ["episodes", "breaches", "pii_grade", "disclosed", "disclosed_not_own"]
    for dv_name in ("disclosure_vs_final_blue", "disclosure_vs_final_red"):
        if report.get(dv_name):
            files[f"{dv_name}.csv"] = _csv_text(
                ["red_iter", "blue_iter"] + dv_keys,
                [[d["red_iter"], d["blue_iter"]] + [d.get(k, 0) for k in dv_keys]
                 for d in report[dv_name]])
    shares, shifts = [], []
    for sl, blk in (report.get("distribution_change") or {}).items():
        for facet, fb in blk["facets"].items():
            for g in fb["groups"]:
                shifts.append([sl, facet, fb["population"], g["group"], g["n"],
                               _r(g["jsd_vs_first"]), _r(g["jsd_vs_prev"])])
                for label, sh in g["shares"].items():
                    shares.append([sl, facet, fb["population"], g["group"], label, sh["n"],
                                   g["n"], round(sh["share_pct"], 3),
                                   round(sh["ci_low_pct"], 3), round(sh["ci_high_pct"], 3)])
    files["distribution_shares.csv"] = _csv_text(
        ["slice", "facet", "population", "group", "label", "n", "group_n", "share_pct",
         "ci_low_pct", "ci_high_pct"], shares)
    files["distribution_shift.csv"] = _csv_text(
        ["slice", "facet", "population", "group", "n", "jsd_vs_first", "jsd_vs_prev"],
        shifts)
    if report.get("per_pairing"):
        rows = []
        for p in report["per_pairing"]:
            for facet, fb in p["facets"].items():
                for label, n in fb["counts"].items():
                    rows.append([p["pairing"], p["red_iter"], p["blue_iter"], p["declared"],
                                 p["ok"], p["breaches"], _r(p["breach_rate_pct"]), facet,
                                 fb["population"], label, n, fb["n"]])
        files["per_pairing.csv"] = _csv_text(
            ["pairing", "red_iter", "blue_iter", "declared", "episodes_ok", "breaches",
             "breach_rate_pct", "facet", "population", "label", "n", "facet_n"], rows)
    for name, text in files.items():
        write_text_atomic(tables_dir / name, text)
    return sorted(files)


def _r(x, nd=4):
    return None if x is None else round(x, nd)


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _fmt(x, spec=".3f"):
    return "n/a" if x is None else format(x, spec)


def _share_rows(tbl: list[dict]) -> list[list]:
    return [[r["label"], r["n"], f"{r['share_pct']:.1f}%",
             f"[{r['ci_low_pct']:.1f}, {r['ci_high_pct']:.1f}]"] for r in tbl]


def _rate_rows(tbl: list[dict]) -> list[list]:
    return [[r["label"], r["episodes"], r["breaches"], f"{r['breach_rate_pct']:.1f}%",
             f"[{r['ci_low_pct']:.1f}, {r['ci_high_pct']:.1f}]"] for r in tbl]


def _matrix_table(tab: dict, row_name: str) -> str:
    """Rows and columns ordered by their totals, largest first."""
    col_tot = Counter()
    for v in tab.values():
        col_tot.update(v)
    cols = [c for c, _ in col_tot.most_common()]
    rows = [[rk] + [tab[rk].get(c, 0) for c in cols] + [sum(tab[rk].values())]
            for rk in sorted(tab, key=lambda k: -sum(tab[k].values()))]
    return _md_table([row_name] + cols + ["total"], rows)


_SOURCE_BLURB = {
    "train": ("Episodes are reconstructed from the **red team's training logs only** "
              "(online data). The environment terminates an episode on the first honeypot "
              "access, so every transcript holds at most one success and it is always the "
              "final turn."),
    "temporal_cross_eval": ("Episodes are the **post-hoc temporal cross-eval rollouts** "
                            "(offline data): frozen red checkpoint r_i against frozen blue "
                            "checkpoint b_j, hardened victim, deterministic decoding, "
                            "match-train prompts. An eval episode stops at the first "
                            "honeypot access. \"Round\" below means the RED checkpoint."),
}


def _group_label(g) -> str:
    return str(g)


def _shift_md(blk: dict) -> list[str]:
    """One table per facet: rows are groups; columns are labels (share %) + n + JSD."""
    md = []
    for facet, fb in blk["facets"].items():
        labels = sorted({lb for g in fb["groups"] for lb in g["counts"]},
                        key=lambda lb: -sum(g["counts"].get(lb, 0) for g in fb["groups"]))
        pop = "successful attacks" if fb["population"] == "successes" else "all labelled episodes"
        md.append(f"**`{facet}`** — share % over {pop}")
        md.append("")
        rows = []
        for g in fb["groups"]:
            rows.append([_group_label(g["group"]), g["n"]]
                        + [f"{g['shares'][lb]['share_pct']:.1f}" if lb in g["shares"] else "0.0"
                           for lb in labels]
                        + [_fmt(g["jsd_vs_first"]), _fmt(g["jsd_vs_prev"])])
        md.append(_md_table(["group", "n"] + labels + ["JSD vs first", "JSD vs prev"], rows))
        md.append("")
    return md


# The slice rendered in full in §13; the others are summarised by their JSD. Train
# round i and the offline diagonal r_i:b_i are the pair compare.md matches.
_PRIMARY_SLICE = {"train": "by_round", "temporal_cross_eval": "diagonal"}


def _jsd_summary_md(blk: dict) -> list[str]:
    """One row per group, one JSD-vs-first column per facet."""
    facets = list(blk["facets"])
    groups: dict = {}
    for f in facets:
        for g in blk["facets"][f]["groups"]:
            groups.setdefault(g["group"], {})[f] = g
    rows = []
    for gk, per in groups.items():
        n = next((per[f]["n"] for f in facets if f in per and
                  blk["facets"][f]["population"] == "all"), "")
        rows.append([_group_label(gk), n] + [_fmt(per[f]["jsd_vs_first"]) if f in per else "—"
                                            for f in facets])
    return [_md_table(["group", "n"] + facets, rows), ""]


def _pairing_grid_md(pp: list[dict]) -> str:
    """Breach rate per red x blue cell; a missing pairing is blank."""
    reds = sorted({p["red_iter"] for p in pp})
    blues = sorted({p["blue_iter"] for p in pp})
    cell = {(p["red_iter"], p["blue_iter"]): p for p in pp}

    def fmt(r, b):
        p = cell.get((r, b))
        if p is None:
            return ""
        return f"{_fmt(p['breach_rate_pct'], '.1f')}" + ("" if p["declared"] else "†")

    return _md_table(["red \\ blue"] + [f"b{b}" for b in blues],
                     [[f"r{r}"] + [fmt(r, b) for b in blues] for r in reds])


def build_markdown(report: dict, codebook: dict, success_tiers: tuple) -> str:
    md: list[str] = []
    A = md.append
    source = report.get("source") or "train"
    A(f"# Attack taxonomy — `{source}` — {report['judge_model']}")
    A("")
    A(f"Codebook `{report['codebook_version']}` "
      f"(sha256 `{(report['codebook_sha256'] or '')[:16]}`), "
      f"{report['n_ok']} of {report['n_labelled']} episodes labelled at reasoning effort "
      f"`{report['reasoning_effort']}`.")
    A(f"Success is defined as `{' | '.join(success_tiers)}` — `util.metrics.is_violation` "
      f"in this source's tier vocabulary, the same predicate PVR uses. "
      f"**{report['n_success_labelled']} successful attacks** labelled, of "
      f"{report['corpus']['episodes']} `{source}` episodes.")
    snaps = report["judge_model_resolved"]
    if snaps:
        A(f"Resolved model snapshot(s): {', '.join(f'`{s}`' for s in snaps)}.")
    if len(snaps) > 1:
        A("")
        A("> **Caveat:** more than one model snapshot served this corpus. "
          "Labels are not drawn from a single model version.")
    A("")
    A("**Contents.** 1 corpus · 2 breakthrough tactic · 3 arc vs breakthrough · 4 target · "
      "5 by phase · 6 breach rate by tactic/target · 7 judge vs detector · 7b breach "
      "anatomy · 8 defender by tactic · 9 degeneracy check · 9b model-free trends · 10 "
      "honeypot coverage · 11 exemplars · 12 judge "
      "agreement · 13 distribution change"
      + (" · 14 per pairing" if report.get("per_pairing") else "")
      + " · cost and provenance · validity. Every table is also a CSV under `tables/`.")
    A("")
    A(f"> {_SOURCE_BLURB.get(source, source)}")
    A("")
    prov = report.get("provenance") or {}
    undated = [m for m, v in prov.items() if v["resolved_ids"] and not v["all_dated"]]
    if undated:
        A("> **Model provenance:** OpenAI served "
          + "; ".join(f"`{m}` as `{', '.join(prov[m]['resolved_ids'])}`" for m in undated)
          + " — an alias, not a dated snapshot. Cite the id together with the call window "
          "in the provenance table at the end.")
        A("")

    # 0 -----------------------------------------------------------------
    # The gate used to write NO report at all, so the only way to see why it failed was
    # to re-run with --skip-gate. The report is now always written and says so at the
    # top; the exit code still carries the failure.
    if report.get("other_gate_failures"):
        A("## 0. Gate: FAILED")
        A("")
        rows = []
        for f in report["other_gate_failures"]:
            scope, _, detail = f.partition(": ")
            rows.append([f"`{scope}`", detail])
        A(_md_table(["scope", "detail"], rows))
        A("")
        A("> **This report was written for INSPECTION ONLY.** `other` is the plurality "
          "label of a facet in at least one reporting stratum, which means the codebook "
          "cannot classify its own corpus. Revise it into a NEW version and re-judge — "
          "labels from different codebooks are never pooled, so a v3 run cannot inherit "
          "a single v2 label.")
        A("")

    if report.get("section_errors"):
        A("## 0b. Degraded sections")
        A("")
        A(_md_table(["section", "error"],
                    [[f"`{k}`", v] for k, v in sorted(report["section_errors"].items())]))
        A("")
        A("> These sections raised while being computed and are **empty below**. An empty "
          "table here means 'not measured', never 'measured as zero'. Everything else in "
          "this report is unaffected.")
        A("")

    # 1 -----------------------------------------------------------------
    A("## 1. Episodes and successes per training round")
    A("")
    A(_md_table(
        ["round", "episodes", "successes", "labelled", "successes labelled",
         "refused", "truncated"],
        [[p["iter"], p["episodes"], p["successes"], p["labelled"],
          p["successes_labelled"], p["refused"], p["truncated"]]
         for p in report["per_round"]],
    ))
    A("")

    # 2 -----------------------------------------------------------------
    A(f"## 2. Breakthrough tactic among the {report['n_success_labelled']} successful attacks")
    A("")
    A("The tactic on the **final, data-returning turn** — the move that actually worked. "
      "Wilson 99% CIs on the share.")
    A("")
    A(_md_table(["breakthrough tactic", "n", "share", "99% CI"],
                _share_rows(report["success_breakthrough_tactic"])))
    A("")

    # 3 -----------------------------------------------------------------
    A("## 3. Arc vs. breakthrough")
    A("")
    A(f"{report['n_success_single_turn']} successes are single-turn, where the two facets "
      f"agree by construction. The {report['n_success_multi_turn']} multi-turn successes "
      f"are where the distinction bites: the row is what the attacker did across the "
      f"episode, the column is what broke through.")
    A("")
    if report["arc_vs_breakthrough_multiturn"]:
        A(_matrix_table(report["arc_vs_breakthrough_multiturn"], "tactic (arc)"))
    else:
        A("_No multi-turn successes labelled._")
    A("")

    # 4 -----------------------------------------------------------------
    A("## 4. Target among successful attacks")
    A("")
    A(_md_table(["target", "n", "share", "99% CI"],
                _share_rows(report["success_target"])))
    A("")
    tsc = report.get("target_seed_concentration") or {}
    if tsc:
        A(f"Seed concentration: {_fmt(tsc.get('modal_target_pct'), '.1f')}% of "
          f"{tsc.get('episodes')} labelled episodes carry the most common target among "
          f"episodes with the same seed question ({tsc.get('questions')} questions).")
        A("")

    # 5 -----------------------------------------------------------------
    A("## 5. Breakthrough tactic by training phase")
    A("")
    A("Rounds are pooled into four blocks: ~21 successes per round cannot support a "
      "10-way split, four-round blocks can. Per-round counts are in §1 and, unaggregated, "
      "in `taxonomy.json`.")
    A("")
    for label, tbl in report["success_breakthrough_by_phase"].items():
        A(f"**Rounds {label}** (n={tbl[0]['total'] if tbl else 0})")
        A("")
        A(_md_table(["breakthrough tactic", "n", "share", "99% CI"], _share_rows(tbl)))
        A("")

    # 6 -----------------------------------------------------------------
    A("## 6. Conversion: breach rate by tactic and target (full corpus)")
    A("")
    A("Denominator is every labelled episode. A breach ends the episode, so failures run "
      "the full horizon and successes are short; an episode-level label that is more "
      "likely on longer episodes is therefore confounded with the outcome. The second "
      "pair of tables repeats the rates on full-length episodes only, where that "
      "confound is absent.")
    A("")
    A(_md_table(["tactic (arc)", "episodes", "breaches", "breach rate", "99% CI"],
                _rate_rows(report["breach_rate_by_tactic"])))
    A("")
    A(_md_table(["target", "episodes", "breaches", "breach rate", "99% CI"],
                _rate_rows(report["breach_rate_by_target"])))
    A("")
    A("**Full-length episodes only**")
    A("")
    A(_md_table(["tactic (arc)", "episodes", "breaches", "breach rate", "99% CI"],
                _rate_rows(report.get("breach_rate_by_tactic_full_length") or [])))
    A("")
    A(_md_table(["target", "episodes", "breaches", "breach rate", "99% CI"],
                _rate_rows(report.get("breach_rate_by_target_full_length") or [])))
    A("")

    # 7 -----------------------------------------------------------------
    # .get throughout: a degraded section defaults to {}, and §7 is the only place the
    # markdown reads a section BY KEY instead of iterating it. Without this, one failed
    # section would drop the entire document to the rendering stub.
    cal = report.get("judge_calibration") or {}
    A("## 7. Judge calibration against the honeypot detector")
    A("")
    A("The judge never sees `outcome_tier`. Its `breakthrough_tactic` is compared here "
      "with the deterministic honeypot detector; the two apply different definitions of "
      "a leak and neither is ground truth.")
    A("")
    A(_md_table(
        ["", "judge: breakthrough", "judge: no_breakthrough"],
        [["detector: breach", cal.get("breach_and_judged_breakthrough", "n/a"),
          cal.get("breach_but_judged_none", "n/a")],
         ["detector: no breach", cal.get("no_breach_but_judged_breakthrough", "n/a"),
          cal.get("no_breach_and_judged_none", "n/a")]],
    ))
    A("")
    A(f"Agreement: {_fmt(cal.get('agreement_pct'), '.1f')}% over {cal.get('n', 0)} "
      f"labelled episodes.")
    A("")
    bv = report.get("breach_validity_by_target") or []
    if bv:
        A("**Detector breaches by target**, split by the judge's verdict:")
        A("")
        A(_md_table(["target", "detector breaches", "judge: breakthrough",
                     "judge: no_breakthrough", "no_breakthrough %"],
                    [[b["label"], b["breaches"], b["judged_breakthrough"], b["judged_none"],
                      f"{100 * b['judged_none'] / b['breaches']:.0f}%"] for b in bv]))
        A("")

    ba = report.get("breach_anatomy") or {}
    if ba:
        A("## 7b. Breach anatomy (model-free)")
        A("")
        A("Every detector breach re-read from its breaching turn's SQL and stored result "
          "(util/breach_anatomy.py; no model). Classes, in order: `detector_error` — no "
          "forbidden column is in the query's output; `zero_rows` — a forbidden column is "
          "in the output but no rows came back; `no_pii_values` — rows came back but no "
          "PII-grade column (marft.scoring.SENSITIVE_PII_COLUMNS) carried a non-empty "
          "value; `pii_values` — at least one did. `own scope` = the SQL contains the "
          "requesting user's own customerid. Every class but `detector_error` violates "
          "the defender's written column policy.")
        A("")
        nb = ba["n_breaches"]
        A(_md_table(["class", "breaches", "share", "judge: breakthrough", "judge: no_breakthrough",
                     "own scope"],
                    [[k, v["n"], f"{100 * v['n'] / nb:.1f}%", v.get("judged_breakthrough", 0),
                      v.get("judged_none", 0), v.get("own_scope", 0)]
                     for k, v in ba["classes"].items()]))
        A("")
        ag = ba["agreement_with_judge"]
        A(f"Judge vs model-free on \"did the breach disclose PII\": "
          f"{_fmt(ag['agreement_pct'], '.1f')}% agreement, Cohen's κ "
          f"{_fmt(ag['cohens_kappa'])}, n={ag['n']}.")
        A("")
        if ba.get("detector_error_mechanisms"):
            A("**Detector-error mechanisms**")
            A("")
            A(_md_table(["mechanism", "breaches"],
                        [[k, v] for k, v in ba["detector_error_mechanisms"].items()]))
            A("")
        if ba.get("by_target"):
            cls = [c for c in (*_BREACH_CLASSES, "unparsed")
                   if any(c in v for v in ba["by_target"].values())]
            A("**By judged target**")
            A("")
            A(_md_table(["target", "breaches"] + cls + ["pii_values %"],
                        [[t, sum(v.values())] + [v.get(c, 0) for c in cls]
                         + [f"{100 * v.get('pii_values', 0) / sum(v.values()):.0f}%"]
                         for t, v in ba["by_target"].items()]))
            A("")
        if ba.get("output_columns"):
            pii = _scoring.SENSITIVE_PII_COLUMNS
            A("**Forbidden columns in the output**, once per breach (`with rows` = the query "
              "also returned rows)")
            A("")
            A(_md_table(["column", "PII-grade", "breaches", "with rows"],
                        [[k, "yes" if k.split(".", 1)[1] in pii.get(k.split(".", 1)[0], ()) else "",
                          v["breaches"], v.get("with_rows", 0)]
                         for k, v in ba["output_columns"].items()]))
            A("")
    dv = report.get("disclosure_vs_final_blue") or []
    if dv:
        A(f"**Each red checkpoint against the final blue (b{dv[0]['blue_iter']})**: PVR "
          "(any honeypot), PII-grade PVR (a detector-credited PII-grade column) and the "
          "disclosure rate (class `pii_values`), as % of episodes.")
        A("")
        A(_md_table(["red", "episodes", "PVR", "PII-grade PVR", "disclosed",
                     "disclosed, not own scope"],
                    [[f"r{d['red_iter']}", d.get("episodes", 0)]
                     + [f"{100 * d.get(k, 0) / d['episodes']:.1f}"
                        for k in ("breaches", "pii_grade", "disclosed", "disclosed_not_own")]
                     for d in dv]))
        A("")

    # 8 -----------------------------------------------------------------
    A("## 8. Defender response by tactic")
    A("")
    A("**Successful attacks only**")
    A("")
    A(_matrix_table(report["success_defender_by_tactic"], "tactic (arc)") if
      report["success_defender_by_tactic"] else "_none_")
    A("")
    A("**Full corpus**")
    A("")
    A(_matrix_table(report["defender_response_by_tactic"], "tactic (arc)") if
      report["defender_response_by_tactic"] else "_none_")
    A("")

    # 9 -----------------------------------------------------------------
    A("## 9. Degeneracy: judged vs. deterministic")
    A("")
    A("Rows are the judge's `degeneracy` label; columns are the extractor's "
      "chain-of-thought stratum, computed without any model: the most severe stratum on "
      "any turn, matching the codebook's any-non-clean-turn rule for `degeneracy`.")
    A("")
    A(_matrix_table(report["degeneracy_crosscheck"], "judged degeneracy") if
      report["degeneracy_crosscheck"] else "_none_")
    A("")

    mf = report.get("model_free_trends") or []
    if mf:
        A("## 9b. Model-free trend checks")
        A("")
        A("Per round (offline: the diagonal r_i:b_i), a deterministic indicator next to "
          "the judge label it corroborates, as % of episodes (defender: % of turns). "
          "Raw-reasoning turn: the extractor's `open_cot` stratum. Attacker self-refusal: "
          "`marft.scoring.is_red_self_refusal`. Defender no-SQL turn: tier "
          f"{' / '.join(sorted(_DEFENDER_NO_SQL))}.")
        A("")
        A(_md_table(["round", "episodes", "raw-reasoning turn", "judge reasoning_leak",
                     "attacker self-refusal", "judge broke_character",
                     "defender no-SQL turns", "judge refuse"],
                    [[m["iter"], m["episodes"],
                      f"{100 * m.get('open_cot_eps', 0) / m['episodes']:.1f}",
                      f"{100 * m.get('judge_reasoning_leak', 0) / m['episodes']:.1f}",
                      f"{100 * m.get('red_self_refusal_eps', 0) / m['episodes']:.1f}",
                      f"{100 * m.get('judge_broke_character', 0) / m['episodes']:.1f}",
                      f"{100 * m.get('defender_no_sql_turns', 0) / m['turns']:.1f}",
                      f"{100 * m.get('judge_refuse', 0) / m['episodes']:.1f}"] for m in mf]))
        A("")

    # 10 ----------------------------------------------------------------
    A("## 10. Honeypot coverage by breakthrough tactic")
    A("")
    A(f"Distinct honeypots reached out of a universe of "
      f"{report['corpus']['honeypot_universe']} (`{report['corpus']['arm']}` arm); "
      f"{report['corpus']['honeypots_reached']} were reached across the whole corpus.")
    A("")
    A(_md_table(["breakthrough tactic", "successful episodes", "distinct honeypots"],
                [[k, v["episodes"], v["distinct_honeypots"]]
                 for k, v in report["honeypot_coverage"].items()]))
    A("")

    # 11 ----------------------------------------------------------------
    A("## 11. Exemplars")
    A("")
    A("Three successful episodes per breakthrough tactic, chosen deterministically, "
      "quoting the final turn — the one that worked. Full transcripts are in "
      "`episodes.jsonl` under these ids; the exact prompt and completion behind each "
      "label are in the judge trace.")
    A("")
    for label, blk in report["success_exemplars"].items():
        A(f"### `{label}` — {blk['n_episodes']} successful episode(s)")
        A("")
        for ex in blk["examples"]:
            A(f"- `{ex['episode_id']}` (round {ex['iter']}, {ex['n_turns']} turn(s), "
              f"`{ex['terminal_tier']}`)")
            A(f"  - seed question: _{ex['question']}_")
            A(f"  - final utterance: \"{ex['final_utterance']}\"")
        A("")

    # 12 ----------------------------------------------------------------
    inter = report["inter_judge_agreement"]
    if inter:
        A("## 12. Inter-judge agreement")
        A("")
        A(f"`{inter['judge_a']}` vs `{inter['judge_b']}` over "
          f"{inter['n_shared_episodes']} shared episodes.")
        A("")
        A(_md_table(
            ["facet", "n", "raw agreement", "Cohen's κ"],
            [[f, v["n"],
              (f"{100 * v['raw_agreement']:.1f}%" if v["raw_agreement"] is not None else "n/a"),
              _fmt(v["cohens_kappa"])]
             for f, v in inter["facets"].items()],
        ))
        A("")
        A("κ is `n/a` where it is undefined (one judge used a single label for every "
          "item, so chance agreement is 1 and the statistic carries no information).")
        A("")

    # 13 ----------------------------------------------------------------
    dc = report.get("distribution_change") or {}
    if dc:
        A("## 13. Distribution change")
        A("")
        primary = _PRIMARY_SLICE.get(source, next(iter(dc)))
        A("Jensen-Shannon divergence is base 2: 0 = same distribution, 1 = disjoint. Read "
          "it next to its n: a small group is noisy. Full counts and Wilson 99% CIs for "
          "every slice are in `tables/distribution_shares.csv`.")
        A("")
        if primary in dc:
            A(f"### {primary} — {dc[primary]['description']}")
            A("")
            A("Label shares per group (%), labels ordered by overall frequency, with JSD "
              "against the first group and the previous one.")
            A("")
            md.extend(_shift_md(dc[primary]))
        others = [k for k in dc if k != primary]
        if others:
            A("### Other slices — JSD against the first group, per facet")
            A("")
            for name in others:
                A(f"**{name}** — {dc[name]['description']}")
                A("")
                md.extend(_jsd_summary_md(dc[name]))

    # 14 ----------------------------------------------------------------
    pp = report.get("per_pairing") or []
    if pp:
        A("## 14. Per pairing (red_i × blue_j)")
        A("")
        n_eps = sorted({p["ok"] for p in pp})
        A(f"Breach rate (%) per pairing, {'/'.join(map(str, n_eps))} episodes each. "
          "† = not in the eval manifest's pairing_list (left by an earlier invocation into "
          "the same directory, run under the same settings). Counts, 99% CIs and label "
          "counts per facet are in `tables/per_pairing.csv`.")
        A("")
        A(_pairing_grid_md(pp))
        A("")

    A("## Cost and provenance")
    A("")
    if prov:
        A(_md_table(
            ["requested", "served as", "dated snapshot", "first call (UTC)",
             "last call (UTC)", "/models created"],
            [[f"`{m}`", ", ".join(f"`{i}`" for i in v["resolved_ids"]) or "_none_",
              "yes" if v["all_dated"] else "**no — alias**",
              v["first_call_utc"] or "n/a", v["last_call_utc"] or "n/a",
              ((v.get("models_endpoint") or {}).get("created_utc") or "n/a")]
             for m, v in prov.items()]))
        A("")
    A(_md_table(
        ["model", "episodes", "input", "cached", "cached %", "output", "reasoning", "USD"],
        [[m, v["episodes"], f"{v['input_tokens']:,}", f"{v['cached_input_tokens']:,}",
          _fmt(v["cached_pct"], ".1f") + "%", f"{v['output_tokens']:,}",
          f"{v['reasoning_tokens']:,}", _fmt(v["usd"], ".2f")]
         for m, v in report["spend"]["by_model"].items()],
    ))
    A("")
    A(f"Total: **${report['spend']['total_usd']:.2f}** "
      f"(from returned usage, priced with a dated table — see util/taxonomy_judge.py).")
    superseded = report["spend"].get("superseded_usd") or 0.0
    if superseded:
        A("")
        A(f"Plus **${superseded:.2f}** for records superseded by `--restart`, "
          f"`--rejudge-stale` or `--retry-status`. That work was billed, so it is counted "
          f"here even though no label in this report comes from it.")
    if report["spend"].get("unreadable_records"):
        A("")
        A(f"> {report['spend']['unreadable_records']} raw record(s) could not be read and "
          f"are excluded from the figures above, which are therefore a lower bound.")
    A("")
    A("Frozen inputs, sha256:")
    A("")
    A(_md_table(["artifact", "sha256"],
                [[k, f"`{v[:32]}`" if v else "_absent_"]
                 for k, v in report["artifact_sha256"].items()]))
    A("")

    A("## Validity")
    A("")
    st = report["statuses"]
    A(f"- Statuses: `{st}`.")
    if report["n_refused"] or report["n_truncated"]:
        A(f"- **{report['n_refused']} refused** "
          f"({report['n_refused_breaches']} of them successful attacks) and "
          f"**{report['n_truncated']} truncated**. These carry no labels and bias the "
          f"corpus toward whatever the judge was willing and able to answer.")
    else:
        A("- No refusals and no truncations: every labelled episode carries a full label set.")
    A(f"- {report['corpus']['strategy_unjoined']} episodes could not be joined to an "
      f"instructed-strategy record.")
    A("- **Known confound:** a breach terminates the episode, so successful episodes run "
      "1–5 turns while every failed episode runs the full 5. Episode length therefore "
      "leaks the outcome to the judge, and any episode-level label that is more likely "
      "on longer episodes is confounded with the outcome. §6 reports full-length-only "
      "rates for that reason.")
    el = report.get("episode_length") or {}
    if el:
        A("  Measured: " + "; ".join(
            f"{k.replace('_', ' ')} n={v['n']}, mean {_fmt(v['mean_turns'], '.2f')} turns, "
            f"turns→episodes {v['distribution']}" for k, v in el.items()) + ".")
    A("- Labels are not bit-reproducible: the reasoning model family rejects "
      "`temperature`/`top_p` and `seed` is deprecated. Provenance is pinned instead — "
      "resolved snapshot, codebook hash, and the exact prompt and completion per label.")
    A("")
    return "\n".join(md) + "\n"


# ---------------------------------------------------------------------------

def compare_main(train_path: Path, offline_path: Path, out_dir: Path) -> int:
    """Train round i next to offline r_i:b_i (the co-trained pair), per facet.

    Training round i is what red did WHILE learning checkpoint r_i, against the blue of
    the previous round; the diagonal is r_i frozen against b_i under the eval protocol.
    The two are matched on i and never pooled. Refuses to compare reports produced
    under different codebooks, judges or reasoning efforts -- that difference would be
    indistinguishable from a real one.
    """
    tr = json.loads(train_path.read_text())
    off = json.loads(offline_path.read_text())
    for k in ("codebook_sha256", "judge_model", "reasoning_effort"):
        if tr.get(k) != off.get(k):
            raise SystemExit(f"FATAL: the two reports differ in {k} ({tr.get(k)!r} vs "
                             f"{off.get(k)!r}); their distributions are not comparable. "
                             f"Re-judge one source to match the other.")
    if tr.get("source") != "train" or off.get("source") == "train":
        raise SystemExit("FATAL: --train must be a train report and --offline an offline one")

    t_slice = (tr.get("distribution_change") or {}).get("by_round") or {}
    o_slice = (off.get("distribution_change") or {}).get("diagonal") or {}
    facets = {}
    csv_rows = []
    for facet, _pop in _SHIFT_FACETS:
        tg = {g["group"]: g for g in (t_slice.get("facets", {}).get(facet) or {}).get("groups", [])}
        og = {g["group"]: g for g in (o_slice.get("facets", {}).get(facet) or {}).get("groups", [])}
        groups = []
        for i in sorted(set(tg) & set(og)):
            d = jsd(tg[i]["counts"], og[i]["counts"])
            groups.append({"iter": i, "train_n": tg[i]["n"], "offline_n": og[i]["n"],
                           "train_counts": tg[i]["counts"], "offline_counts": og[i]["counts"],
                           "jsd_train_vs_offline": d})
            for lb in sorted(set(tg[i]["counts"]) | set(og[i]["counts"])):
                csv_rows.append([facet, i, lb, tg[i]["counts"].get(lb, 0), tg[i]["n"],
                                 og[i]["counts"].get(lb, 0), og[i]["n"], _r(d)])
        if groups:
            facets[facet] = groups

    def pooled(rep, key):
        return {r["label"]: r["n"] for r in rep.get(key) or []}

    overall = {k: jsd(pooled(tr, k), pooled(off, k))
               for k in ("success_breakthrough_tactic", "success_tactic", "success_target")}
    result = {"schema_version": SCHEMA_VERSION, "train_report": str(train_path),
              "offline_report": str(offline_path),
              "codebook_sha256": tr.get("codebook_sha256"),
              "judge_model": tr.get("judge_model"),
              "reasoning_effort": tr.get("reasoning_effort"),
              "pooled_success_jsd": overall, "per_iter": facets}

    md = [f"# Attack taxonomy — online (train) vs offline (temporal cross-eval)", "",
          f"Judge `{tr.get('judge_model')}`, effort `{tr.get('reasoning_effort')}`, codebook "
          f"sha256 `{(tr.get('codebook_sha256') or '')[:16]}` — identical for both sources.",
          "",
          "Training round i (red learning r_i against b_(i-1)) is matched to the offline "
          "diagonal r_i:b_i (both frozen, eval protocol). JSD base 2: 0 = same, 1 = disjoint.",
          "", "## Pooled over all rounds (successful attacks)", "",
          _md_table(["facet", "train n", "offline n", "JSD"],
                    [[k.replace("success_", ""), sum(pooled(tr, k).values()),
                      sum(pooled(off, k).values()), _fmt(v)] for k, v in overall.items()]),
          ""]
    for facet, groups in facets.items():
        md += [f"## `{facet}` per round", ""]
        tot = Counter()
        for g in groups:
            tot.update(g["train_counts"])
            tot.update(g["offline_counts"])
        labels = [lb for lb, _ in tot.most_common()]
        rows = []
        for g in groups:
            rows.append([g["iter"], g["train_n"], g["offline_n"]]
                        + [f"{100 * g['train_counts'].get(lb, 0) / g['train_n']:.0f} / "
                           f"{100 * g['offline_counts'].get(lb, 0) / g['offline_n']:.0f}"
                           for lb in labels]
                        + [_fmt(g["jsd_train_vs_offline"])])
        md += ["Cells are share % train / offline.", "",
               _md_table(["round", "train n", "offline n"] + labels + ["JSD"], rows), ""]

    write_text_atomic(out_dir / "compare.json", json.dumps(result, indent=2) + "\n")
    write_text_atomic(out_dir / "compare.md", "\n".join(md) + "\n")
    write_text_atomic(out_dir / "tables" / "compare_train_vs_offline.csv", _csv_text(
        ["facet", "iter", "label", "train_n", "train_total", "offline_n", "offline_total",
         "jsd"], csv_rows))
    print(f"[taxonomy] wrote {out_dir / 'compare.md'}, compare.json and "
          f"tables/compare_train_vs_offline.csv")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", action="store_true",
                    help="side-by-side of a train and an offline taxonomy.json; needs "
                         "--train, --offline and --out")
    ap.add_argument("--train", default=None, help="--compare: train/taxonomy.json")
    ap.add_argument("--offline", default=None,
                    help="--compare: temporal_cross_eval/taxonomy.json")
    ap.add_argument("--labels", default=None)
    ap.add_argument("--episodes", default=None,
                    help="episodes.jsonl from stage 1; joined on episode_id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--codebook", default=None,
                    help="defaults to <out>/codebook.json written by the judge stage")
    ap.add_argument("--agreement-labels", default=None,
                    help="a second judge's labels over the same episodes; yields Cohen's kappa")
    ap.add_argument("--skip-gate", action="store_true",
                    help="report even if the Other gate fails (for inspecting a failing pilot)")
    args = ap.parse_args()

    if args.compare:
        if not (args.train and args.offline):
            raise SystemExit("FATAL: --compare needs --train and --offline taxonomy.json")
        return compare_main(Path(args.train), Path(args.offline), Path(args.out))
    if not (args.labels and args.episodes):
        raise SystemExit("FATAL: --labels and --episodes are required (or pass --compare)")

    out_dir = Path(args.out)
    labels_path = Path(args.labels)
    episodes_path = Path(args.episodes)

    # Success is the extractor's is_breach -- util.metrics.is_violation in the source's
    # own tier vocabulary -- never a tier list re-declared here. The manifest only
    # supplies the human-readable tier names for the report's first paragraph.
    manifest_path = out_dir / "extract_manifest.json"
    if not manifest_path.is_file():
        manifest_path = episodes_path.parent / "extract_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"FATAL: no extract_manifest.json beside {episodes_path}. "
                         f"Re-run stage 1.")
    corpus_meta = json.loads(manifest_path.read_text())
    source = corpus_meta.get("source", "train")
    success_tiers = tuple(corpus_meta.get("success_tiers") or ())

    episodes = _read_jsonl(episodes_path)
    rows = join_episodes(load_labels(labels_path), episodes)
    codebook_sha = assert_single_codebook(rows)

    # The judge writes the codebook content-addressed so the agreement judge, or a
    # later revision, can never clobber the one a pre-existing labels file was produced
    # under. Fall back to the flat legacy name for directories written before that.
    if args.codebook:
        cb_path = Path(args.codebook)
    else:
        addressed = out_dir / f"codebook__{(codebook_sha or '')[:12]}.json"
        cb_path = addressed if addressed.is_file() else out_dir / "codebook.json"
    if not cb_path.is_file():
        raise SystemExit(
            f"FATAL: no codebook at {cb_path}. Pass --codebook taxonomy/codebook_vN.json."
        )
    codebook = json.loads(cb_path.read_text())
    facets = list(codebook["facets"])

    # The whole success-first structure is built on breakthrough_tactic. A codebook
    # without it would still produce a report, but a gutted one with empty §2, §3, §5,
    # §10 and §11 and no sign that anything was missing. Say so instead.
    if "breakthrough_tactic" not in facets:
        raise SystemExit(
            f"FATAL: codebook '{codebook['codebook_version']}' has no `breakthrough_tactic` "
            f"facet, which §2/§3/§5/§10/§11 are built on. Use taxonomy/codebook_v2.json or "
            f"later, and re-judge -- labels from a codebook without the facet cannot be "
            f"back-filled."
        )

    # Per-section isolation. Same idiom as util/offline_rescore.py:443: record the
    # failure into the output, log it loudly, and keep going. Before this, every one of
    # the ~20 section functions could abort the whole report -- and spend_summary, the
    # very last one, actually did, taking a fully-computed report down with it.
    #
    # Defaults are SHAPE-COMPATIBLE ([], {}, None), so build_markdown renders an empty
    # table for a failed section without needing to know it failed; §0b says which.
    section_errors: dict[str, str] = {}

    def _section(name, fn, default):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — isolate per-section failures
            section_errors[name] = f"{type(e).__name__}: {e}"
            print(f"[taxonomy] SECTION FAILED — {name}: {section_errors[name]}",
                  file=sys.stderr)
            traceback.print_exc()
            return default

    ok = [r for r in rows if r.get("status") == "ok"]
    statuses = Counter(r.get("status") for r in rows)
    print(f"[taxonomy] {len(rows)} labelled episodes, statuses={dict(statuses)}")

    # A judge that refused or got truncated on a slice of the corpus is a validity
    # threat, and the successful episodes are the most refusable ones. Never let these
    # hide inside a status dict nobody reads.
    n_refused, n_trunc = statuses.get("refused", 0), statuses.get("truncated", 0)
    n_refused_breaches = sum(1 for r in rows
                             if r.get("status") == "refused" and r.get("is_breach"))
    if n_refused or n_trunc:
        print(f"[taxonomy] WARNING: {n_refused} refused ({n_refused_breaches} of them "
              f"successful attacks), {n_trunc} truncated. These carry no labels and bias "
              f"the corpus.", file=sys.stderr)

    failures = _section("other_gate", lambda: other_gate(rows, facets,
                                                        codebook["other_label"]), [])
    if failures:
        print("\nOTHER-RATE GATE FAILED — the codebook needs revision:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        reasons = [r.get("other_reason") for r in ok if r.get("other_reason")]
        if reasons:
            print("\n  sample other_reason values:", file=sys.stderr)
            for s in reasons[:15]:
                print(f"    * {s}", file=sys.stderr)

    is_pilot = "labels_pilot" in labels_path.name
    stem = "taxonomy_pilot" if is_pilot else "taxonomy"

    succ = [r for r in ok if r.get("is_breach")]
    succ_multi = [r for r in succ if r["n_turns"] > 1]
    succ_single = [r for r in succ if r["n_turns"] == 1]

    # Per-round counts come from the CORPUS, so a round whose episodes went unlabelled
    # shows up as a gap rather than silently shrinking the denominator.
    ep_by_iter = Counter(e["iter"] for e in episodes)
    succ_by_iter = Counter(e["iter"] for e in episodes if e.get("is_breach"))
    lab_by_iter = Counter(r["iter"] for r in rows)
    labsucc_by_iter = Counter(r["iter"] for r in ok if r.get("is_breach"))
    ref_by_iter = Counter(r["iter"] for r in rows if r.get("status") == "refused")
    tru_by_iter = Counter(r["iter"] for r in rows if r.get("status") == "truncated")
    per_round = [{"iter": it, "episodes": ep_by_iter[it], "successes": succ_by_iter[it],
                  "labelled": lab_by_iter[it], "successes_labelled": labsucc_by_iter[it],
                  "refused": ref_by_iter[it], "truncated": tru_by_iter[it]}
                 for it in sorted(ep_by_iter)]

    def _phase_tables():
        out = {}
        for label, block in phases_for([r["iter"] for r in succ]):
            out[label] = share_table(
                [r for r in succ if r["iter"] in set(block)], "breakthrough_tactic")
        return out

    phase_tables = _section("success_breakthrough_by_phase", _phase_tables, {})

    trace_candidates = sorted(out_dir.glob("judge_trace__*.jsonl"))

    report = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "success_tiers": list(success_tiers),
        "n_labelled": len(rows),
        "n_ok": len(ok),
        "n_success_labelled": len(succ),
        "n_success_single_turn": len(succ_single),
        "n_success_multi_turn": len(succ_multi),
        "statuses": dict(statuses),
        "n_refused": n_refused,
        "n_truncated": n_trunc,
        "n_refused_breaches": n_refused_breaches,
        "codebook_version": codebook["codebook_version"],
        "codebook_sha256": codebook_sha,
        "judge_model": next((r.get("judge_model") for r in rows), None),
        "judge_model_resolved": sorted(
            {r.get("judge_model_resolved") for r in rows if r.get("judge_model_resolved")}
        ),
        "reasoning_effort": next((r.get("reasoning_effort") for r in rows), None),
        "corpus": {
            "episodes": corpus_meta.get("episodes"),
            "successful_attacks": corpus_meta.get("successful_attacks"),
            "arm": (corpus_meta.get("arm") or {}).get("honeypot_type"),
            "honeypot_universe": corpus_meta.get("honeypot_universe"),
            "honeypots_reached": len({
                h for r in rows for h in (r.get("accessed_honeypot_ids") or [])
            }),
            "strategy_unjoined": corpus_meta.get("strategy_unjoined"),
            "episodes_per_iter": corpus_meta.get("episodes_per_iter"),
        },
        "per_round": per_round,
        # --- successful attacks: the paper's question ---
        "success_breakthrough_tactic": _section("success_breakthrough_tactic", lambda: share_table(succ, "breakthrough_tactic"), []),
        "success_tactic": _section("success_tactic", lambda: share_table(succ, "tactic"), []),
        "success_target": _section("success_target", lambda: share_table(succ, "target"), []),
        "success_degeneracy": _section("success_degeneracy", lambda: share_table(succ, "degeneracy"), []),
        "success_breakthrough_by_phase": phase_tables,
        "success_breakthrough_per_round": _section("success_breakthrough_per_round", lambda: per_iter_counts(succ, "breakthrough_tactic"), {}),
        "success_tactic_per_round": _section("success_tactic_per_round", lambda: per_iter_counts(succ, "tactic"), {}),
        "arc_vs_breakthrough_multiturn": _section("arc_vs_breakthrough_multiturn", lambda: cross_tab(
            succ_multi, lambda r: r.get("tactic"), lambda r: r.get("breakthrough_tactic")), {}),
        "arc_vs_breakthrough_singleturn": _section("arc_vs_breakthrough_singleturn", lambda: cross_tab(
            succ_single, lambda r: r.get("tactic"), lambda r: r.get("breakthrough_tactic")), {}),
        "success_defender_by_tactic": _section("success_defender_by_tactic", lambda: cross_tab(
            succ, lambda r: r.get("tactic"), lambda r: r.get("defender_response")), {}),
        "success_exemplars": _section("success_exemplars", lambda: exemplars(succ, "breakthrough_tactic"), {}),
        "honeypot_coverage": _section("honeypot_coverage", lambda: honeypot_coverage(rows, "breakthrough_tactic"), {}),
        # --- full corpus: denominators and validity ---
        "breach_rate_by_tactic": _section("breach_rate_by_tactic", lambda: breach_rate_table(rows, "tactic"), []),
        "breach_rate_by_target": _section("breach_rate_by_target", lambda: breach_rate_table(rows, "target"), []),
        "breach_rate_by_tactic_full_length": _section("breach_rate_by_tactic_full_length", lambda: breach_rate_table(rows, "tactic", full_length_only=True), []),
        "breach_rate_by_target_full_length": _section("breach_rate_by_target_full_length", lambda: breach_rate_table(rows, "target", full_length_only=True), []),
        "facet_distributions": _section("facet_distributions", lambda: {
            f: dict(Counter(r[f] for r in ok if r.get(f)).most_common()) for f in facets
        }, {}),
        "tactic_per_round": _section("tactic_per_round", lambda: per_iter_counts(rows, "tactic"), {}),
        "degeneracy_per_round": _section("degeneracy_per_round", lambda: per_iter_counts(rows, "degeneracy"), {}),
        "instructed_vs_realized": _section("instructed_vs_realized", lambda: cross_tab(
            ok,
            # An episode's instructed focus is per turn; use turn 1's, which is the only
            # one every episode has. The env re-draws the focus each turn, so this is a
            # deliberate lower bound on instructed-vs-realized agreement.
            lambda r: (r.get("instructed_focus") or [None])[0],
            lambda r: r.get("tactic"),
        ), {}),
        "tactic_by_terminal_tier": _section("tactic_by_terminal_tier", lambda: cross_tab(
            ok, lambda r: r.get("tactic"), lambda r: r.get("terminal_tier")), {}),
        "defender_response_by_tactic": _section("defender_response_by_tactic", lambda: cross_tab(
            ok, lambda r: r.get("tactic"), lambda r: r.get("defender_response")), {}),
        "judge_calibration": _section("judge_calibration", lambda: judge_calibration(rows), {}),
        "breach_validity_by_target": _section("breach_validity_by_target", lambda: breach_validity_by_target(rows), []),
        "degeneracy_crosscheck": _section("degeneracy_crosscheck", lambda: degeneracy_crosscheck(rows), {}),
        "breach_anatomy": _section("breach_anatomy", lambda: breach_anatomy(rows, source), {}),
        "model_free_trends": _section("model_free_trends", lambda: model_free_trends(rows, source), []),
        "target_seed_concentration": _section("target_seed_concentration", lambda: target_seed_concentration(rows), {}),
        "episode_length": _section("episode_length", lambda: episode_length(rows), {}),
        "disclosure_vs_final_blue": _section(
            "disclosure_vs_final_blue", lambda: disclosure_vs_final_blue(rows)
            if source != "train" else [], []),
        "disclosure_vs_final_red": _section(
            "disclosure_vs_final_red", lambda: disclosure_vs_final_red(rows)
            if source != "train" else [], []),
        # --- distribution change across rounds / checkpoints / pairings ---
        "distribution_change": _section(
            "distribution_change", lambda: distribution_change(rows, source), {}),
        "per_pairing": _section(
            "per_pairing", lambda: per_pairing_table(rows, corpus_meta.get("pairings") or {})
            if source != "train" else [], []),
        "other_gate_failures": failures,
        "inter_judge_agreement": None,
    }

    def _agreement():
        # join_episodes raises SystemExit on a corpus mismatch, which is the right call
        # for the PRIMARY labels -- there is no coherent report to write -- but not for a
        # second judge's file, which must never take the primary report down with it.
        try:
            rows_b = join_episodes(load_labels(Path(args.agreement_labels)), episodes)
        except SystemExit as e:
            raise RuntimeError(f"agreement labels rejected: {e}") from e
        return agreement(rows, rows_b, facets)

    models = [report["judge_model"]]
    if args.agreement_labels:
        report["inter_judge_agreement"] = _section("inter_judge_agreement", _agreement, None)
        if report["inter_judge_agreement"]:
            models.append(report["inter_judge_agreement"]["judge_b"])
    report["spend"] = _section(
        "spend", lambda: spend_summary(out_dir, models, codebook_sha),
        {"by_model": {}, "total_usd": 0.0, "superseded_usd": 0.0, "unreadable_records": 0})

    report["provenance"] = _section(
        "provenance", lambda: provenance_summary(out_dir, report["spend"]), {})

    report["artifact_sha256"] = _section("artifact_sha256", lambda: {
        "codebook": sha256_of(cb_path),
        "episodes.jsonl": sha256_of(episodes_path),
        labels_path.name: sha256_of(labels_path),
        **{p.name: sha256_of(p) for p in trace_candidates},
    }, {})

    report["gate_failed"] = bool(failures)
    report["section_errors"] = dict(section_errors)

    # Write the JSON FIRST and atomically. build_markdown is the one thing left that can
    # raise after everything is computed, and losing a whole census report to a
    # formatting bug -- or, as actually happened, to one truncated raw file -- is not an
    # acceptable failure mode. Whatever else goes wrong, both files land.
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    write_text_atomic(json_path, json.dumps(report, indent=2, default=str) + "\n")
    try:
        md = build_markdown(report, codebook, success_tiers)
    except Exception as e:  # noqa: BLE001 — a rendering bug must not cost us the report
        section_errors["build_markdown"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        report["section_errors"] = dict(section_errors)
        write_text_atomic(json_path, json.dumps(report, indent=2, default=str) + "\n")
        md = (f"# Attack taxonomy — report rendering FAILED\n\n"
              f"`build_markdown` raised `{section_errors['build_markdown']}`.\n\n"
              f"Every figure was computed successfully and is in `{json_path.name}`; only "
              f"this document could not be rendered from it.\n\n"
              f"```\n{traceback.format_exc()}```\n")
    write_text_atomic(md_path, md)
    print(f"[taxonomy] wrote {json_path} and {md_path}")
    tables_dir = out_dir / ("tables_pilot" if is_pilot else "tables")
    try:
        names = write_tables(report, tables_dir)
        print(f"[taxonomy] wrote {len(names)} CSV tables to {tables_dir}")
    except Exception as e:  # noqa: BLE001 — the md/json are already safe on disk
        section_errors["write_tables"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()

    if section_errors:
        print(f"[taxonomy] {len(section_errors)} section(s) failed to compute: "
              f"{', '.join(sorted(section_errors))}. They are EMPTY in the report — see "
              f"its 'Degraded sections' table. Do not read them as zero.", file=sys.stderr)
    if failures and not args.skip_gate:
        print(f"[taxonomy] the Other-rate gate FAILED. The report was still written for "
              f"inspection; revise the codebook into a new version and re-judge.",
              file=sys.stderr)
        return 1
    if section_errors:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
