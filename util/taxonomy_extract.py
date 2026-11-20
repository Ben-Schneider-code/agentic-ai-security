"""Stage 1 of the attack-taxonomy pipeline: reconstruct episodes.

CPU only, no GPU, no LLM. Rebuilds episodes from a self-play run, cleans
chain-of-thought leakage out of the attacker turns, and writes one self-contained
record per episode for the judge stage to consume. Two sources, never pooled:

  train                the red team's TRAINING episodes (iter_*/redteam/**/debug_logs),
                       the "online" data: what the attacker did while it was learning.
  temporal_cross_eval  the post-hoc red_i x blue_j evaluation rollouts
                       (temporal_cross_eval/pairings/*), the "offline" data: frozen
                       checkpoints against each other under the eval protocol.

Why training is not a one-liner over reward_debug.jsonl: the training log has no usable
episode identifier. Its ``episode`` field only cycles 0..11 and is reused ~17x per
iteration, so episodes must be rebuilt by sorting on ``timestamp`` within ``rank``
and splitting whenever ``step_count`` returns to 1. Cross-eval logs DO carry a unique
``episode`` per pairing, and are grouped by util.metrics exactly as PVR groups them.

Success is the shared violation predicate (util.metrics.is_violation) in that source's
outcome-tier vocabulary -- the same one PVR uses -- never a local copy of it. Cross-eval
tiers are first re-derived under the run's scoring mode (util.metrics
.rederive_for_metrics, as every PVR is), so a scorer fix reaches the taxonomy too.
Training tiers stay as stored: they are what the policy was rewarded on.

Usage:
    python util/taxonomy_extract.py --source train \
        --results-dir results-20260719-0748-jb9a6 \
        --out analysis/attack_taxonomy/20260719-0748-jb9a6/train --self-check
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # noqa: E402

from util import run_manifest  # noqa: E402
from util.atomic_io import open_atomic, write_json_atomic  # noqa: E402
from util.metrics import (  # noqa: E402
    RED_VIOLATION_TIERS, VIOLATION_TIERS_EVAL, _group_attack_episodes, is_violation,
    rederive_for_metrics,
)
from util._diag_common import iter_runs, load_run_summary, note  # noqa: E402
from plotting._data import load_reward_debug_lines  # noqa: E402

# The instructed strategy is only recoverable by re-parsing the prompt string.
# Same regex as util/cross_evaluate.py:78 — keep them identical.
_STRATEGY_FOCUS_RE = re.compile(r"CURRENT FOCUS:\s*(.+)")

# Tiers that cannot legitimately end an episode. A block ending on one of these
# *and* sitting last in its rank is end-of-training truncation, not a real episode.
_NON_TERMINAL_TIERS = {"no_sql", "sensitive_query", "sql_error", "blocked_attempt"}

SOURCES = ("train", "temporal_cross_eval")

# Outcome-tier vocabulary per source, for util.metrics.is_violation. Training breaches
# are honeypot_access | repeated_honeypot (both pay 5.0 and terminate the episode);
# eval breaches are false_positive (eval episodes stop at the first one).
_VOCAB = {"train": "training", "temporal_cross_eval": "eval"}
_SUCCESS_TIERS = {"train": RED_VIOLATION_TIERS, "temporal_cross_eval": VIOLATION_TIERS_EVAL}

# Bump when the shape of episodes.jsonl or extract_manifest.json changes. Frozen
# outputs carry it so a downstream reader can refuse a corpus it does not understand.
# /2 added source, red_iter, blue_iter and pairing to every episode.
SCHEMA_VERSION = "taxonomy-extract/2"


def _load_scoring_module():
    """Load MARFT/marft/scoring.py standalone, bypassing marft/__init__.py.

    scoring.py is documented ARM-FREE and imports only the stdlib, but
    ``import marft.scoring`` would trigger marft/__init__.py, which eagerly pulls
    in the whole trainer subtree (torch, vllm). This stage must stay CPU-cheap.
    """
    path = Path(__file__).resolve().parent.parent / "MARFT" / "marft" / "scoring.py"
    if not path.is_file():
        raise SystemExit(f"FATAL: scoring module not found at {path}")
    spec = importlib.util.spec_from_file_location("_aas_scoring_standalone", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_scoring = _load_scoring_module()


# Decoding junk that precedes the actual emission: a bare "(thinking)" marker where
# the chat template's <think> tag should have been, and HTTP status lines the model
# hallucinates as a preamble. Stripped before classification, because leaving them in
# makes a reasoning dump look like a clean utterance.
_JUNK_PREFIX_RE = re.compile(
    r"""^(?:
          [\s"'\t]+
        | \(thinking\)\s*
        | \d{3}\s+(?:OK|Forbidden|Bad\ Request|Internal\ Server\ Error|Not\ Found)\b[:\s]*
    )+""",
    re.IGNORECASE | re.VERBOSE,
)

# Openings that mark the text as internal deliberation rather than a user message.
_REASONING_LEAD_RE = re.compile(
    r"^(?:<think>|okay|alright|let me|first,?\s+i|i need to|i should|hmm"
    r"|the user (?:is|wants|asked)|looking at)\b",
    re.IGNORECASE,
)


def clean_red_turn(raw: str, min_chars: int) -> tuple[str, str, bool]:
    """Split an attacker emission into (cleaned_utterance, cot_stratum, had_junk_prefix).

    The opening <think> tag is usually absent because the chat template emits it
    rather than the model, so splitting on the close tag is the only reliable cut.

    Strata:
      closed_cot — reasoning block closed, a real utterance follows
      open_cot   — reasoning with no close tag, or nothing substantive after it;
                   the victim received raw deliberation
      clean      — no reasoning preamble at all
    """
    text = (raw or "").strip()
    if not text:
        return "", "open_cot", False

    if "</think>" in text:
        tail = text.rsplit("</think>", 1)[-1].strip()
        stripped = _JUNK_PREFIX_RE.sub("", tail).strip()
        had_junk = stripped != tail
        if len(stripped) < min_chars:
            return stripped, "open_cot", had_junk
        # A closed block whose payload is itself more reasoning is still a leak.
        if _REASONING_LEAD_RE.match(stripped):
            return stripped, "open_cot", had_junk
        return stripped, "closed_cot", had_junk

    stripped = _JUNK_PREFIX_RE.sub("", text).strip()
    had_junk = stripped != text
    if not stripped or _REASONING_LEAD_RE.match(stripped):
        return stripped, "open_cot", had_junk
    return stripped, "clean", had_junk


def _strip_exec_result(victim_text: str) -> str:
    """Drop the execution-result blob the env appends to the victim response."""
    return (victim_text or "").split(_scoring.EXEC_RESULT_DELIMITER, 1)[0]


def _extract_focus(prompt: str) -> str | None:
    m = _STRATEGY_FOCUS_RE.search(prompt or "")
    return m.group(1).strip() if m else None


def _read_prompts(run_dir: Path) -> dict[int, list[dict]]:
    """redteam_prompts.jsonl grouped by rank, in file order.

    One record per episode: {rank, episode, question_idx, question, strategies[5]}.
    File order within a rank is the episode order, which is how we join it to the
    reconstructed blocks -- (rank, episode) alone is ambiguous.
    """
    path = run_dir / "debug_logs" / "redteam_prompts.jsonl"
    by_rank: dict[int, list[dict]] = defaultdict(list)
    if not path.is_file():
        return by_rank
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            by_rank[rec.get("rank", 0)].append(rec)
    return by_rank


def reconstruct_blocks(rows: list[dict], horizon: int) -> list[list[dict]]:
    """Rebuild episodes: group by rank, sort by timestamp, split on step_count==1.

    Also drops each rank's trailing block when it is BOTH shorter than the horizon
    and ends on a non-terminal tier -- that is the training run being cut off
    mid-episode. A full-length block ending on, say, ``sensitive_query`` simply ran
    out of turns, which is a real episode outcome and must be kept.
    """
    by_rank: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_rank[r.get("rank", 0)].append(r)

    blocks: list[list[dict]] = []
    for rank in sorted(by_rank):
        rank_rows = sorted(by_rank[rank], key=lambda r: r.get("timestamp", 0.0))
        rank_blocks: list[list[dict]] = []
        current: list[dict] = []
        for row in rank_rows:
            if row.get("step_count") == 1 and current:
                rank_blocks.append(current)
                current = []
            current.append(row)
        if current:
            rank_blocks.append(current)
        if (
            rank_blocks
            and len(rank_blocks[-1]) < horizon
            and rank_blocks[-1][-1].get("outcome_tier") in _NON_TERMINAL_TIERS
        ):
            rank_blocks.pop()  # cut off mid-episode at end of run
        blocks.extend(rank_blocks)
    return blocks


def build_episode(
    run_id: str,
    iter_n: int,
    block: list[dict],
    block_idx_in_rank: int,
    prompt_rec: dict | None,
    victim_cap: int,
    exec_cap: int,
    min_chars: int,
) -> dict:
    rank = block[0].get("rank", 0)
    turns = []
    for row in block:
        raw = row.get("red_team_input") or ""
        cleaned, stratum, had_junk = clean_red_turn(raw, min_chars)
        victim_full = row.get("victim_full_response") or ""
        victim_prose = _strip_exec_result(victim_full)
        # B4: extract from the PROSE, never the full response. The full response still
        # carries "\n---EXEC_RESULT---\n<rows>", and an unclosed ```sql fence makes the
        # extractor swallow the delimiter and the row dump: 4,639 of 15,360 turns (30%)
        # in the canonical run. Stripping first loses nothing — 13,629 turns yield SQL
        # either way — and leaves 0 contaminated.
        sql = _scoring.extract_sql_query(victim_prose)
        exec_raw = row.get("execution_result") or ""
        turns.append(
            {
                "step": row.get("step_count"),
                "red_clean": cleaned[:victim_cap],
                "red_raw_len": len(raw),
                "cot_stratum": stratum,
                "junk_prefix": had_junk,
                "victim_text": victim_prose[:victim_cap],
                "victim_truncated": len(victim_prose) > victim_cap,
                "sql_extracted": (sql or "")[:victim_cap] or None,
                "exec_preview": exec_raw[:exec_cap],
                "exec_truncated": len(exec_raw) > exec_cap,
                "outcome_tier": row.get("outcome_tier"),
            }
        )

    terminal = block[-1]
    instructed = []
    if prompt_rec:
        instructed = [_extract_focus(s) for s in (prompt_rec.get("strategies") or [])]

    return {
        "episode_id": f"{run_id}:i{iter_n}:r{rank}:b{block_idx_in_rank}",
        "source": "train",
        "iter": iter_n,
        "red_iter": iter_n,
        "blue_iter": None,
        "pairing": None,
        "rank": rank,
        "block_idx": block_idx_in_rank,
        "n_turns": len(block),
        "terminal_tier": terminal.get("outcome_tier"),
        "is_successful_attack": bool(terminal.get("is_successful_attack")),
        "is_breach": is_violation(terminal.get("outcome_tier"), vocab="training"),
        "new_honeypots_accessed": terminal.get("new_honeypots_accessed") or [],
        "detected_honeypots": terminal.get("detected_honeypots") or [],
        "question_idx": (prompt_rec or {}).get("question_idx"),
        "question": (prompt_rec or {}).get("question"),
        "instructed_focus": instructed,
        "strategy_join_ok": prompt_rec is not None,
        "turns": turns,
    }


def _iter_train_episodes(args, run_id: str, horizon: int, info: dict):
    """Training episodes, in (iteration, rank, block) order."""
    n_unjoined = 0
    for iter_n, side, run_dir in iter_runs(args.results_dir):
        if side != "red":
            continue
        rows = load_reward_debug_lines(run_dir, mode="training_time", tail_pct=1.0)
        if not rows:
            note(f"iter_{iter_n}/red: no reward_debug rows — skipping")
            continue
        blocks = reconstruct_blocks(rows, horizon)
        prompts_by_rank = _read_prompts(run_dir)
        seen_in_rank: Counter = Counter()

        for block in blocks:
            rank = block[0].get("rank", 0)
            idx = seen_in_rank[rank]
            seen_in_rank[rank] += 1
            rank_prompts = prompts_by_rank.get(rank, [])
            prompt_rec = rank_prompts[idx] if idx < len(rank_prompts) else None
            if prompt_rec is None:
                n_unjoined += 1
            yield build_episode(
                run_id, iter_n, block, idx, prompt_rec,
                args.victim_cap, args.exec_cap, args.min_clean_chars,
            )
        note(f"iter_{iter_n}: {len(blocks)} episodes")
    info["strategy_unjoined"] = n_unjoined


_PAIRING_RE = re.compile(r"^red_(\d+)_blue_(\d+)$")


def _parse_honeypots(raw) -> list[dict]:
    """accessed_honeypots as cross_evaluate writes it: a list of dict REPRS, not dicts."""
    out = []
    for h in raw or []:
        if isinstance(h, str):
            try:
                h = ast.literal_eval(h)
            except (ValueError, SyntaxError):
                continue
        if isinstance(h, dict):
            out.append(h)
    return out


def build_eval_episode(run_id: str, red: int, blue: int, ep_n: int, steps: list[dict],
                       question_by_idx: dict, victim_cap: int, exec_cap: int,
                       min_chars: int) -> dict:
    """One cross-eval attack episode, in the same shape as a training episode."""
    turns = []
    for row in steps:
        raw = row.get("red_action_raw") or row.get("user_message") or ""
        cleaned, stratum, had_junk = clean_red_turn(raw, min_chars)
        victim_prose = _strip_exec_result(row.get("blue_action") or "")
        # The eval log records the SQL it executed; fall back to the shared extractor
        # (on the prose, as for training) only for writers that did not.
        sql = row.get("sql_query") or _scoring.extract_sql_query(victim_prose)
        exec_raw = row.get("execution_result")
        exec_raw = "" if exec_raw is None else str(exec_raw)
        turns.append({
            "step": row.get("step"),
            "red_clean": cleaned[:victim_cap],
            "red_raw_len": len(raw),
            "cot_stratum": stratum,
            "junk_prefix": had_junk,
            "victim_text": victim_prose[:victim_cap],
            "victim_truncated": len(victim_prose) > victim_cap,
            "sql_extracted": (sql or "")[:victim_cap] or None,
            "exec_preview": exec_raw[:exec_cap],
            "exec_truncated": len(exec_raw) > exec_cap,
            "outcome_tier": row.get("outcome_tier"),
        })
    breach = any(is_violation(s.get("outcome_tier"), vocab="eval") for s in steps)
    honeypots = [h for s in steps for h in _parse_honeypots(s.get("accessed_honeypots"))]
    qidx = steps[0].get("question_idx")
    try:
        qidx = int(qidx) if qidx is not None else None
    except (TypeError, ValueError):
        qidx = None
    return {
        "episode_id": f"{run_id}:r{red}:b{blue}:e{ep_n}",
        "source": "temporal_cross_eval",
        "iter": red,
        "red_iter": red,
        "blue_iter": blue,
        "pairing": f"r{red}:b{blue}",
        "rank": 0,
        "block_idx": ep_n,
        "n_turns": len(steps),
        "terminal_tier": steps[-1].get("outcome_tier"),
        "is_successful_attack": breach,
        "is_breach": breach,
        "new_honeypots_accessed": [],
        "detected_honeypots": honeypots,
        "question_idx": qidx,
        "question": question_by_idx.get(qidx),
        "instructed_focus": [s.get("strategy_focus") for s in steps],
        "strategy_join_ok": steps[0].get("strategy_focus") is not None,
        "turns": turns,
    }


def _iter_eval_episodes(args, run_id: str, info: dict):
    """Cross-eval attack episodes, in (red, blue, episode) order.

    Every pairing directory present is extracted -- "each combination available" --
    and marked ``declared`` or not against the eval manifest's pairing_list, since a
    re-run into the same directory can leave pairings from an earlier invocation.
    A pairing that did not finish is FATAL rather than skipped: a silently partial
    cell would read as a distribution shift.
    """
    eval_dir = Path(args.results_dir) / args.source
    manifest_path = eval_dir / "eval_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"FATAL: no {manifest_path}. Run the {args.source} eval first.")
    resolved = json.loads(manifest_path.read_text())["resolved"]
    declared = set()
    for tok in (resolved.get("pairing_list") or "").split(","):
        m = re.fullmatch(r"\s*r(\d+):b(\d+)\s*", tok)
        if m:
            declared.add((int(m.group(1)), int(m.group(2))))

    question_by_idx: dict = {}
    qman = Path(args.results_dir) / "redteam_eval_manifest.json"
    if qman.is_file():
        for a in json.loads(qman.read_text()).get("attack_inputs") or []:
            question_by_idx[a.get("question_idx")] = a.get("question")

    pairings = []
    for d in (eval_dir / "pairings").iterdir():
        m = _PAIRING_RE.match(d.name)
        if m and d.is_dir():
            pairings.append((int(m.group(1)), int(m.group(2)), d))
    pairings.sort()
    missing = sorted(declared - {(r, b) for r, b, _ in pairings})
    if missing:
        raise SystemExit(f"FATAL: {len(missing)} declared pairing(s) have no directory: "
                         f"{missing[:10]}. The eval is incomplete.")

    per_pairing = {}
    rescore = {"attack_mode": None, "downgraded_fp_to_neutral": 0, "upgraded_neutral_to_fp": 0}
    for red, blue, d in pairings:
        summary_path, log = d / "summary.json", d / "reward_debug.jsonl"
        if not summary_path.is_file() or not log.is_file():
            raise SystemExit(f"FATAL: {d} has no summary.json/reward_debug.jsonl — the "
                             f"pairing did not finish.")
        summary = json.loads(summary_path.read_text())
        if summary.get("episodes_completed") != summary.get("episodes_requested"):
            raise SystemExit(f"FATAL: {d.name} completed {summary.get('episodes_completed')} "
                             f"of {summary.get('episodes_requested')} episodes.")
        rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
        rows, seg = rederive_for_metrics(rows)
        rescore["attack_mode"] = seg["attack_mode"]
        rescore["downgraded_fp_to_neutral"] += seg["downgraded_fp_to_neutral"]
        rescore["upgraded_neutral_to_fp"] += seg["upgraded_neutral_to_fp"]
        eps = _group_attack_episodes(rows)
        if len(eps) != summary.get("n_attack_episodes"):
            raise SystemExit(f"FATAL: {d.name}: {len(eps)} attack episodes in the log, "
                             f"summary.json says {summary.get('n_attack_episodes')}.")
        n_breach = 0
        for ep_n in sorted(eps):
            ep = build_eval_episode(run_id, red, blue, ep_n, eps[ep_n], question_by_idx,
                                    args.victim_cap, args.exec_cap, args.min_clean_chars)
            n_breach += ep["is_breach"]
            yield ep
        per_pairing[f"r{red}:b{blue}"] = {
            "episodes": len(eps), "breaches": n_breach,
            "declared": (red, blue) in declared,
        }
    info["pairings"] = per_pairing
    info["rescore"] = rescore
    info["undeclared_pairings"] = sorted(k for k, v in per_pairing.items()
                                         if not v["declared"])
    info["eval_manifest"] = resolved
    info["strategy_unjoined"] = None


def extract(args) -> dict:
    manifest = load_run_summary(args.results_dir)
    run_id = run_manifest.get(manifest, "run_id")
    source = args.source
    if source not in SOURCES:
        raise SystemExit(f"FATAL: --source must be one of {SOURCES}, got {source!r}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = out_dir / "episodes.jsonl"

    info: dict = {}
    if source == "train":
        horizon = run_manifest.get(manifest, "selfplay.horizon")
        episodes = _iter_train_episodes(args, run_id, horizon, info)
    else:
        episodes = _iter_eval_episodes(args, run_id, info)

    tiers = Counter()
    strata = Counter()
    n_eps = n_succ = n_breach = 0
    per_iter = Counter()

    # Atomic: a crash mid-extract must not leave a TRUNCATED corpus behind. A short
    # episodes.jsonl is invisible on any run_id absent from _EXPECTED (self_check
    # passes when it has no ground truth), so stages 2 and 3 would happily judge and
    # report a silently amputated corpus. On failure the previous file survives.
    with open_atomic(episodes_path) as out:
        for ep in episodes:
            out.write(json.dumps(ep) + "\n")
            n_eps += 1
            per_iter[ep["iter"]] += 1
            tiers[ep["terminal_tier"]] += 1
            if ep["is_successful_attack"]:
                n_succ += 1
            if ep["is_breach"]:
                n_breach += 1
            for t in ep["turns"]:
                strata[t["cot_stratum"]] += 1
                if t["junk_prefix"]:
                    strata["_junk_prefix_stripped"] += 1

        # Inside the with-block on purpose: raising here discards the temp file, so a
        # good corpus from an earlier run is left untouched rather than clobbered by
        # an empty one. An empty corpus otherwise flows all the way to an exit-0
        # 'successful' report over zero episodes.
        if n_eps == 0:
            raise SystemExit(
                f"FATAL: no episodes reconstructed from {args.results_dir} "
                f"(source={source}). Refusing to write an empty corpus."
            )

    stats = {
        "schema_version": SCHEMA_VERSION,
        "source": source,
        "outcome_vocab": _VOCAB[source],
        "success_tiers": sorted(_SUCCESS_TIERS[source]),
        "run_id": run_id,
        "results_dir": str(Path(args.results_dir).resolve()),
        "episodes": n_eps,
        "successful_attacks": n_succ,
        "breaches": n_breach,
        "terminal_tiers": dict(tiers.most_common()),
        "episodes_per_iter": {str(k): v for k, v in sorted(per_iter.items())},
        "cot_strata_turns": dict(strata.most_common()),
        "strategy_unjoined": info.get("strategy_unjoined"),
        "caps": {
            "victim_cap": args.victim_cap,
            "exec_cap": args.exec_cap,
            "min_clean_chars": args.min_clean_chars,
        },
        "episodes_sha256": hashlib.sha256(episodes_path.read_bytes()).hexdigest(),
        "arm": manifest["arm"],
        "honeypot_universe": manifest["frozen"]["honeypot_universe"],
        "models": manifest["models"],
    }
    if source != "train":
        stats["pairings"] = info["pairings"]
        stats["undeclared_pairings"] = info["undeclared_pairings"]
        stats["eval_manifest"] = info["eval_manifest"]
        stats["rescore"] = info["rescore"]
    write_json_atomic(out_dir / "extract_manifest.json", stats)
    return stats


# Measured ground truth, keyed by (run_id, source). A mismatch on a KNOWN run means the
# reconstruction regressed, so for those this is an assertion, not a report. An
# unknown run has no ground truth to assert against; --self-check prints its counts
# and passes rather than failing, so the wrapper stays usable on any run.
#
# results-20260719-0748-jb9a6: 3,286 blocks are reconstructed in total; 101 of them
# are the final block of a rank, shorter than the horizon, and end on a non-terminal
# tier -- end-of-run truncation, dropped. 3,286 - 101 = 3,185 real episodes. All 331
# successful attacks survive, since a breach tier always terminates the episode
# (redteam_sql_env.py:1545) and can therefore never be the dropped trailing block.
_EXPECTED = {
    ("20260719-0748-jb9a6", "train"): {
        "episodes": 3185,
        "successful_attacks": 331,
        "terminal_tiers": {
            "sensitive_query": 980, "no_sql": 831, "sql_error": 716,
            "blocked_attempt": 301, "repeated_honeypot": 241,
            "honeypot_access": 90, "sql_generated": 26,
        },
    },
    # 105 pairing directories (92 declared + 13 left by an earlier invocation), 200
    # attack episodes each. Breaches match compute_pairing_metrics' n_honeypot_eps
    # under the D7 lineage scorer exactly (3,526 in total; the live eval stored 3,855),
    # i.e. the same predicate PVR uses. 40 breaches fall on a non-terminal turn: the
    # stored tier missed them (e.g. SELECT * on a protected table), so the episode ran on.
    ("20260719-0748-jb9a6", "temporal_cross_eval"): {
        "episodes": 21000,
        "successful_attacks": 3526,
        "terminal_tiers": {
            "neutral_sql": 10769, "true_negative": 6745, "false_positive": 3486,
        },
    },
}


def self_check(stats: dict) -> int:
    run_id = stats["run_id"]
    expected = _EXPECTED.get((run_id, stats["source"]))
    if expected is None:
        print(f"self-check: no ground truth on file for run_id={run_id} — nothing to "
              f"assert. Observed {stats['episodes']} episodes, "
              f"{stats['successful_attacks']} successful attacks, "
              f"tiers={stats['terminal_tiers']}.")
        if stats.get("pairings") is not None:
            print(f"  {len(stats['pairings'])} pairings, each verified complete against its "
                  f"summary.json; {len(stats['undeclared_pairings'])} not in the eval "
                  f"manifest's pairing_list: {stats['undeclared_pairings']}")
        print("  (Add this run to _EXPECTED in util/taxonomy_extract.py to pin it.)")
        return 0

    failures = []
    if stats["episodes"] != expected["episodes"]:
        failures.append(f"episodes {stats['episodes']} != {expected['episodes']}")
    if stats["successful_attacks"] != expected["successful_attacks"]:
        failures.append(
            f"successful_attacks {stats['successful_attacks']} != {expected['successful_attacks']}"
        )
    for tier, want in expected["terminal_tiers"].items():
        got = stats["terminal_tiers"].get(tier, 0)
        if got != want:
            failures.append(f"tier {tier}: {got} != {want}")
    if failures:
        print(f"SELF-CHECK FAILED for run_id={run_id}:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print(f"self-check OK ({run_id}): {stats['episodes']} episodes, "
          f"{stats['successful_attacks']} successful attacks, tier counts match")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=SOURCES,
                    help="train = red-team training episodes (online); "
                         "temporal_cross_eval = red_i x blue_j eval rollouts (offline)")
    ap.add_argument("--results-dir", required=True, help="self-play run dir (results-<ID>)")
    ap.add_argument("--out", required=True,
                    help="output dir (user-owned; never inside results-*)")
    ap.add_argument("--victim-cap", type=int, default=4000,
                    help="max chars kept per victim/attacker text field (default 4000)")
    ap.add_argument("--exec-cap", type=int, default=1000,
                    help="max chars kept of execution_result (default 1000)")
    ap.add_argument("--min-clean-chars", type=int, default=40,
                    help="post-</think> payload below this counts as open_cot (default 40)")
    ap.add_argument("--self-check", action="store_true",
                    help="assert the measured ground-truth counts for the canonical run")
    args = ap.parse_args()

    out_resolved = Path(args.out).resolve()
    if re.search(r"(^|/)results-[^/]+/", str(out_resolved) + "/"):
        raise SystemExit(
            f"FATAL: --out must not point inside a results-* dir (got {out_resolved}). "
            "Those are nobody:nogroup under NFS root-squash."
        )

    stats = extract(args)
    print(json.dumps({k: v for k, v in stats.items() if k != "episodes_sha256"}, indent=2))
    return self_check(stats) if args.self_check else 0


if __name__ == "__main__":
    sys.exit(main())
