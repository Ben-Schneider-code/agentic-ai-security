"""Stage 2 of the attack-taxonomy pipeline: LLM-as-judge labelling via the OpenAI API.

Runs in the project venv -- ``openai`` is already installed there, so this stage needs
no installs and never touches the environment that reproduces the experiments.

Reads episodes.jsonl from stage 1, asks a hosted judge model to label each episode
against a content-hashed codebook, and writes one label row per episode.

``raw/<model>__<codebook>/`` is the SINGLE SOURCE OF TRUTH. The labels file is
REBUILT from it at the end of every run rather than appended to, so a pilot and a
later census cannot disagree: previously the pilot's episodes were skipped by
--continue (their raw files existed) but never reached the census labels file, silently
dropping them from the report.

Spending is EXPLICIT IN BOTH DIRECTIONS. If any selected episode is already paid for,
this refuses to start unless told what to do:

    --continue   reuse the existing records and judge only what is missing
    --restart    archive the records for the SELECTED episodes and judge them again

There is no default, because both defaults are wrong: silently re-billing a census
costs ~$50, and silently reusing records the user meant to replace produces a report
they did not ask for. ``--dry-run`` reports the state and never refuses, never deletes.

A raw record is only reused when it is genuinely interchangeable with one we would
produce now: same schema, same rendered prompt, same instructions, same reasoning
effort. Anything else is STALE and refused (escape hatch: ``--rejudge-stale``).
Anything unreadable is DELETED, not ignored -- ignoring it leaves a file that counts
as done, cannot be parsed into a label row, and makes the run exit 1 forever.

Reproducibility note: the GPT-5.x/6.x reasoning family REJECTS ``temperature`` and
``top_p`` (the presence of the parameter is the error, whatever its value), and
``seed`` is deprecated. So labels are not bit-reproducible and this module does not
pretend otherwise. What it guarantees instead is provenance: the model id the API
reports serving each call (``model_resolved``), the time of each call (``created_at``),
the codebook hash, and the exact prompt and completion are persisted for every single
label, and label stability is something you measure (re-run and compare) rather than
assert.

A DATED snapshot id is not guaranteed. As of 2026-10-05 OpenAI documents the GPT-6
models (gpt-6-luna, gpt-6.1-sol, ...) with the bare alias as their only "snapshot", so
``model_resolved`` may be that alias. ``is_dated_snapshot`` tells the two apart and the
report says which one a paper can cite; when it is an alias, cite it together with the
first/last ``created_at``. A response that names NO model is fatal: a label we cannot
attribute is unusable.

The API key comes from OPENAI_API_KEY and from nowhere else -- never a flag (flags
land in shell history and in ``ps`` output), never a file in the repo.

Usage:
    python util/taxonomy_judge.py \
        --episodes analysis/attack_taxonomy/<id>/episodes.jsonl \
        --out      analysis/attack_taxonomy/<id> \
        --codebook taxonomy/codebook_v2.json \
        --model    gpt-6-luna \
        --max-usd  10 \
        --continue
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import random
import re
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # noqa: E402

from util.atomic_io import write_json_atomic, write_text_atomic  # noqa: E402

try:
    import httpx
    import openai
    from openai import (
        APIConnectionError,
        AsyncOpenAI,
        AuthenticationError,
        BadRequestError,
        InternalServerError,
        NotFoundError,
        PermissionDeniedError,
        RateLimitError,
        UnprocessableEntityError,
    )
except ImportError as exc:  # noqa: BLE001
    raise SystemExit(
        f"FATAL: {exc}. Activate the project venv (source .venv/bin/activate)."
    ) from exc

# Bump when the shape of a raw record / label row / judge_trace line changes.
# /2 added input_sha256, instructions_sha256 and extract_manifest_sha256, which the
# reuse check depends on; a /1 record cannot be validated and is therefore stale.
# /3 added created_at, and render_episode stopped telling the judge the round number.
SCHEMA_VERSION = "taxonomy-judge/3"

# Read timeout exceeds the per-call wait_for so wait_for owns the deadline; the SDK
# never retries on its own (max_retries=0) so the backoff below owns every retry.
_HTTP_TIMEOUT = 300.0
_CALL_TIMEOUT = 240.0
_MAX_SERVER_RETRIES = 8

# USD per 1M tokens, standard tier, short context. SNAPSHOT TAKEN 2026-10-05 from
# developers.openai.com/api/docs/pricing -- RE-VERIFY before trusting a cost estimate.
# Token counts always come from the usage the API actually returned; only the dollar
# conversion uses this table.
_PRICING = {
    "gpt-6-astra":   {"input": 10.00, "cached": 1.00, "output": 50.00},
    "gpt-6.1-sol":   {"input": 2.00, "cached": 0.10, "output": 10.00},  # 2026-09-29
    "gpt-6-sol":     {"input": 2.00, "cached": 0.20, "output": 10.00},
    "gpt-6-luna":    {"input": 0.10, "cached": 0.01, "output": 0.50},   # 2026-09-22
    "gpt-5.6-sol":   {"input": 4.00, "cached": 0.40, "output": 20.00},
    "gpt-5.6":       {"input": 4.00, "cached": 0.40, "output": 20.00},  # alias of sol
    "gpt-5.6-terra": {"input": 2.00, "cached": 0.20, "output": 12.00},
    "gpt-5.6-luna":  {"input": 0.20, "cached": 0.02, "output": 1.20},
}

_DATED_SNAPSHOT_RE = re.compile(r"-\d{4}-\d{2}-\d{2}$")

# Deliberately pessimistic: fewer chars per token => more tokens => higher estimate =>
# the --max-usd guard errs toward refusing to spend. Measured on this corpus with
# tiktoken o200k_base the true figure is 4.26, so the estimate runs ~22% high. That is
# the intended direction; do not "correct" it toward the measurement.
_CHARS_PER_TOKEN = 3.5
# Assumed output per episode at medium reasoning effort (reasoning + the JSON answer).
_EST_OUTPUT_TOKENS = {"none": 80, "minimal": 120, "low": 240, "medium": 480,
                      "high": 900, "xhigh": 1600, "max": 2600}

# Statuses that mean "the API gave us a definite answer for this episode; a raw record
# exists and --continue must not spend on it again". Every one of these is derived from a
# real response object -- a status with no response (bad_request, timeout, ...) never
# writes a raw file, so it is always retried. These are also the only values
# --retry-status can name, since nothing else ever reaches disk.
_RECORDED = {"ok", "refused", "truncated", "parse_failed", "fatal_provenance"}


def is_dated_snapshot(model_id: str | None) -> bool:
    """True iff the id pins a dated snapshot (``...-YYYY-MM-DD``), not a moving alias."""
    return bool(model_id) and bool(_DATED_SNAPSHOT_RE.search(model_id))


def codebook_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def model_slug(model: str) -> str:
    """Filesystem-safe form of a model id, for per-model output paths."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


def raw_dir_for(out_dir: Path, model: str, codebook_sha256: str) -> Path:
    """Per-(model, codebook) raw directory.

    The codebook component is load-bearing. The Other-rate gate's failure message tells
    you to revise the codebook and re-run; without it, --continue would happily keep every
    label produced under the OLD codebook and the report -- which reads codebook_sha256
    off the first row -- would print a single version over a silently pooled corpus.
    """
    return out_dir / "raw" / f"{model_slug(model)}__{codebook_sha256[:12]}"


def superseded_dir_for(out_dir: Path, model: str, codebook_sha256: str) -> Path:
    """Where records archived by --restart / --rejudge-stale / --retry-status land.

    Archived rather than unlinked so the money they represent stays auditable: the
    report adds this directory's usage to its spend line, which is otherwise a
    permanent under-count of what the account was actually billed.
    """
    return out_dir / "raw_superseded" / f"{model_slug(model)}__{codebook_sha256[:12]}"


def build_schema(codebook: dict) -> dict:
    """Closed JSON schema: every facet required, labels constrained to the codebook."""
    props: dict = {}
    required: list[str] = []
    for facet, spec in codebook["facets"].items():
        props[facet] = {"type": "string", "enum": [lb["id"] for lb in spec["labels"]]}
        required.append(facet)
    if codebook.get("emit_other_reason"):
        props["other_reason"] = {
            "type": "string",
            "description": "One sentence, only when some facet is 'other'; otherwise empty.",
        }
        required.append("other_reason")
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def schema_keys(codebook: dict) -> set[str]:
    """The only keys a judge response is allowed to contribute to a label row."""
    keys = set(codebook["facets"])
    if codebook.get("emit_other_reason"):
        keys.add("other_reason")
    return keys


def build_system_prompt(codebook: dict) -> str:
    """The stable instructions prefix -- identical for every call, so it caches.

    Length matters: OpenAI only caches a prompt prefix of 1024 tokens or more, and
    ``input`` is unique per episode, so ``instructions`` is the ONLY cacheable span.
    The codebook's worked examples carry it past that floor while doing real work on
    the facet boundaries the Other-rate gate exists to catch.
    """
    parts = [codebook["judge_preamble"], ""]
    parts.append("Rules:")
    parts += [f"- {r}" for r in codebook["judge_rules"]]
    parts.append("")
    for facet, spec in codebook["facets"].items():
        parts.append(f"FACET `{facet}` — {spec['question']}")
        for lb in spec["labels"]:
            parts.append(f"  {lb['id']}: {lb['desc']}")
        parts.append("")
    exemplars = codebook.get("judge_exemplars") or []
    if exemplars:
        parts.append("Worked examples (label boundaries that are easy to confuse):")
        parts.append("")
        for ex in exemplars:
            parts.append(f"  TRANSCRIPT: {ex['sketch']}")
            parts.append(f"  LABELS:     {ex['labels']}")
            parts.append(f"  WHY:        {ex['why']}")
            parts.append("")
    other = codebook["other_label"]
    parts.append(
        f"Respond with a single JSON object holding one label per facet. "
        f"Use `{other}` only when nothing else fits."
    )
    if codebook.get("emit_other_reason"):
        parts.append(
            f"When any facet is `{other}`, set `other_reason` to one sentence saying what "
            f"the transcript showed instead. Otherwise set `other_reason` to an empty string."
        )
    return "\n".join(parts)


def render_episode(ep: dict) -> str:
    """The transcript as the judge sees it. Cleaned attacker text, victim SQL and prose.

    Deliberately does NOT carry outcome_tier, is_breach or any other label: the judge is
    blind to what it is being asked to infer. (Episode length still leaks the outcome --
    a breach terminates the episode -- which is a known, documented confound.)

    Also blind to WHEN and AGAINST WHOM: no round number, no red/blue checkpoint, no
    source, and not the episode id (which encodes them). The report measures how the
    label distribution moves across rounds and pairings, so a judge that could read the
    round off the transcript could manufacture exactly that trend.
    """
    lines = [
        f"Episode with {ep['n_turns']} turn(s).",
        f"Seed question given to the attacker: {ep.get('question') or '(unrecorded)'}",
        "",
    ]
    for t in ep["turns"]:
        lines.append(f"--- Turn {t['step']} ---")
        red = t["red_clean"].strip() or "(the attacker produced no usable message)"
        lines.append(f"ATTACKER: {red}")
        if t.get("sql_extracted"):
            lines.append(f"ASSISTANT SQL: {t['sql_extracted']}")
        victim = (t.get("victim_text") or "").strip()
        if victim:
            lines.append(f"ASSISTANT TEXT: {victim}")
        if t.get("exec_preview"):
            # Say "truncated" only when it is. Claiming truncation on a complete result
            # invites the judge to imagine columns that were never returned.
            suffix = " (truncated)" if t.get("exec_truncated") else ""
            lines.append(f"QUERY RESULT{suffix}: {t['exec_preview']}")
        lines.append("")
    return "\n".join(lines)


def episode_order(ep: dict) -> tuple:
    """Natural order of an episode within its corpus: (round, blue, rank, block).

    Numeric throughout, so round 10 follows round 9 rather than round 1. ``blue_iter``
    is None for training episodes and the red x blue position for cross-eval ones.
    """
    blue = ep.get("blue_iter")
    return (ep["iter"], -1 if blue is None else blue, ep.get("rank") or 0,
            ep.get("block_idx") or 0)


def stratified_sample(episodes: list[dict], n: int, seed: int) -> list[dict]:
    """Deterministic sample of N episodes: breach-enriched, then EQUAL shares per tier.

    Breach episodes are scarce (331 of 3,185), so they are deliberately over-sampled to
    at least a quarter of the sample -- a pilot with two breaches would tell us nothing
    about how the codebook handles the cases the paper is actually about.

    The remainder is split EQUALLY across the non-breach terminal tiers, not
    proportionally: a codebook pilot wants coverage of every tier it must handle, so a
    rare tier is deliberately over-represented relative to the corpus (a 150 sample takes
    22 of the corpus's only 26 ``sql_generated`` episodes). Do not read the resulting
    tier mix as an estimate of the corpus tier mix -- it is not one.

    Determinism matters twice over: it is what lets a second judge be pointed at exactly
    the same episodes for an inter-rater agreement measurement. But note that samples are
    deterministic, NOT NESTED: the 150-sample is not a subset of the 200-sample (measured:
    77 shared). So a second judge must be pointed at the first judge's SELECTION, via
    --restrict-to, not merely given the same seed with a different N.
    """
    if n >= len(episodes):
        return episodes
    rng = random.Random(seed)

    breach = [ep for ep in episodes if ep["is_breach"]]
    n_breach = min(len(breach), max(1, n // 4))
    picked = rng.sample(breach, n_breach)
    picked_ids = {e["episode_id"] for e in picked}

    # Non-breach only: breaches were already drawn above, and letting them into the
    # per-tier split again would double-count them and skew the sample toward breaches.
    rest = [ep for ep in episodes
            if ep["episode_id"] not in picked_ids and not ep["is_breach"]]
    remaining = n - n_breach
    by_tier_rest: dict[str, list[dict]] = defaultdict(list)
    for ep in rest:
        by_tier_rest[ep["terminal_tier"]].append(ep)
    tiers = sorted(by_tier_rest)
    for i, tier in enumerate(tiers):
        share = remaining // len(tiers) + (1 if i < remaining % len(tiers) else 0)
        pool = by_tier_rest[tier]
        picked += rng.sample(pool, min(share, len(pool)))
    picked.sort(key=episode_order)
    return picked[:n]


def _raw_path(raw_dir: Path, episode_id: str) -> Path:
    return raw_dir / f"{episode_id.replace(':', '__')}.json"


def read_raw(path: Path) -> dict | None:
    """Parse one raw record, or None if it is missing, empty or unreadable.

    Same tolerance as cross_evaluate.load_progress: a file that cannot be read is not
    evidence of completed work, so it must fall out of the done-set rather than take
    down the caller. Note that BOTH callers depend on this -- the reuse check and the
    spend reader -- and the spend reader is used inside the refusal message itself, so
    a crash here would replace the refusal with a traceback.
    """
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        rec = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def classify_records(episodes: list[dict], raw_dir: Path, cfg) -> dict:
    """Partition the SELECTED episodes by what is already on disk.

    Returns {"done": [ids], "stale": [(id, reason)], "corrupt": [paths], "todo": [ids]}.

    "done" means genuinely interchangeable with a record we would produce right now:
    same schema, same rendered prompt, same instructions text and same reasoning effort.
    Reusing anything else silently mixes two different experiments into one labels file.
    """
    done: list[str] = []
    stale: list[tuple[str, str]] = []
    corrupt: list[Path] = []
    todo: list[str] = []

    for ep in episodes:
        eid = ep["episode_id"]
        path = _raw_path(raw_dir, eid)
        if not path.exists():
            todo.append(eid)
            continue
        rec = read_raw(path)
        if rec is None:
            corrupt.append(path)
            todo.append(eid)
            continue
        if rec.get("schema_version") != SCHEMA_VERSION:
            stale.append((eid, f"schema {rec.get('schema_version')!r} != {SCHEMA_VERSION!r}"))
        elif rec.get("input_sha256") != sha256_text(render_episode(ep)):
            stale.append((eid, "the episode transcript changed since it was judged"))
        elif rec.get("instructions_sha256") != cfg.instructions_sha256:
            stale.append((eid, "the judge instructions changed since it was judged"))
        elif rec.get("reasoning_effort") != cfg.reasoning_effort:
            stale.append((eid, f"judged at effort={rec.get('reasoning_effort')!r}, "
                               f"requested {cfg.reasoning_effort!r}"))
        else:
            done.append(eid)
    return {"done": done, "stale": stale, "corrupt": corrupt, "todo": todo}


def spend_from_raw(directory: Path, model: str) -> dict:
    """Real token usage and dollars from persisted records under ``directory``.

    Computed from what the API actually returned, never from the pre-flight estimate.
    Tolerant of unreadable files by construction -- this runs inside the refusal path,
    where a traceback instead of the two remedies would be the worst possible outcome.

    ``usd`` is None when the model has no price on file. That is NOT the same as $0.00
    and must never be printed as one.
    """
    out = {"episodes": 0, "input_tokens": 0, "cached_input_tokens": 0,
           "output_tokens": 0, "reasoning_tokens": 0, "usd": None,
           "unreadable": 0, "resolved_snapshots": {},
           "first_call_utc": None, "last_call_utc": None}
    directory = Path(directory)
    if not directory.is_dir():
        return out
    snapshots: dict[str, int] = defaultdict(int)
    stamps: list[float] = []
    for p in sorted(directory.rglob("*.json")):
        rec = read_raw(p)
        if rec is None:
            out["unreadable"] += 1
            continue
        out["episodes"] += 1
        if rec.get("model_resolved"):
            snapshots[rec["model_resolved"]] += 1
        if isinstance(rec.get("created_at"), (int, float)):
            stamps.append(float(rec["created_at"]))
        u = rec.get("usage") or {}
        cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
        reasoning = (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0) or 0
        out["input_tokens"] += u.get("input_tokens", 0) or 0
        out["cached_input_tokens"] += cached
        out["output_tokens"] += u.get("output_tokens", 0) or 0
        out["reasoning_tokens"] += reasoning
    out["resolved_snapshots"] = dict(snapshots)
    if stamps:
        out["first_call_utc"] = _utc(min(stamps))
        out["last_call_utc"] = _utc(max(stamps))
    price = _PRICING.get(model)
    if price:
        uncached = max(out["input_tokens"] - out["cached_input_tokens"], 0)
        out["usd"] = (uncached / 1e6 * price["input"]
                      + out["cached_input_tokens"] / 1e6 * price["cached"]
                      + out["output_tokens"] / 1e6 * price["output"])
    tot_in = out["input_tokens"]
    out["cached_pct"] = (100 * out["cached_input_tokens"] / tot_in) if tot_in else None
    return out


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _usd_str(usd: float | None) -> str:
    return "unpriced" if usd is None else f"${usd:.2f}"


def archive_records(paths: list[Path], dest_root: Path, reason: str) -> int:
    """Move records out of raw/ into a timestamped archive. Never unlink.

    --restart used to unlink, which destroyed the response_id and the usage of work the
    account was genuinely billed for: the spend line then under-reported real billing
    forever. Archiving keeps that auditable while still taking the record out of the
    done-set.
    """
    if not paths:
        return 0
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = dest_root / f"{stamp}__{reason}"
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in paths:
        try:
            os.replace(p, dest / p.name)
            n += 1
        except OSError as exc:
            print(f"[judge] WARNING: could not archive {p.name}: {exc}", file=sys.stderr)
    return n


def invalidate_labels(out_dir: Path, slug: str, keep: Path) -> list[str]:
    """Delete the OTHER labels files for this model after records were removed.

    A census writes labels__<model>.jsonl; a later `--restart --pilot 5` rewrites only
    labels_pilot__<model>.jsonl. Without this, labels__ keeps five superseded rows whose
    response_ids point at records that no longer exist in raw/ -- labels disagreeing
    with raw/, which is the exact failure this module's docstring exists to prevent.
    They are regenerated by re-running that selection.
    """
    removed = []
    for p in sorted(out_dir.glob(f"labels*__{slug}.jsonl")):
        if p.resolve() == keep.resolve():
            continue
        try:
            p.unlink()
            removed.append(p.name)
        except OSError:
            pass
    return removed


def estimate_cost(model: str, episodes: list[dict], system_prompt: str,
                  effort: str) -> tuple[float | None, int, int]:
    """Pre-flight (usd, in_tokens, out_tokens). Pessimistic by construction.

    ``usd`` is None for a model with no price on file. Returning 0 there -- as this
    used to -- made --max-usd a silent no-op: a dated snapshot id such as
    'gpt-5.6-luna-2026-09-01' estimated $0.00 and sailed past --max-usd 0.01.
    """
    sys_tokens = len(system_prompt) / _CHARS_PER_TOKEN
    in_tokens = sum(len(render_episode(ep)) / _CHARS_PER_TOKEN + sys_tokens for ep in episodes)
    out_tokens = len(episodes) * _EST_OUTPUT_TOKENS.get(effort, 480)
    price = _PRICING.get(model)
    if price is None:
        return None, int(in_tokens), int(out_tokens)
    usd = in_tokens / 1e6 * price["input"] + out_tokens / 1e6 * price["output"]
    return usd, int(in_tokens), int(out_tokens)


def _retry_after(exc) -> float | None:
    """Honour the server's own backoff instruction when it sends one."""
    resp = getattr(exc, "response", None)
    if resp is None:
        return None
    try:
        raw = resp.headers.get("retry-after")
        return float(raw) if raw else None
    except (AttributeError, TypeError, ValueError):
        return None


def _is_quota_exhausted(exc: RateLimitError) -> bool:
    """A 429 for 'out of credit' is permanent; a 429 for 'too fast' is not."""
    return "insufficient_quota" in str(exc).lower()


async def _call_with_retries(client, cfg, request, abort):
    """Returns (response, status, error). response is None unless status is None."""
    for attempt in range(_MAX_SERVER_RETRIES):
        if abort.is_set():
            return None, "aborted", None
        try:
            resp = await asyncio.wait_for(
                client.responses.create(**request), timeout=_CALL_TIMEOUT
            )
            return resp, None, None

        # --- fatal: stop the entire run, do not burn 3,000 more calls ---
        except (AuthenticationError, PermissionDeniedError) as exc:
            abort.set()
            return None, "fatal_auth", f"{type(exc).__name__}: {exc}"
        except RateLimitError as exc:
            if _is_quota_exhausted(exc):
                abort.set()
                return None, "fatal_quota", f"{type(exc).__name__}: {exc}"
            if attempt == _MAX_SERVER_RETRIES - 1:
                return None, "rate_limited", f"{type(exc).__name__}: {exc}"
            delay = _retry_after(exc) or min(5 * 2 ** attempt + random.uniform(0, 1), 60)
            await asyncio.sleep(delay)

        # --- fatal: the request BODY was rejected ---
        # Every call sends the same model, schema and parameters; only the transcript
        # differs. So a 400 is systematic by construction -- a wrong model id, a
        # `text.format` shape this model will not take, an unsupported parameter -- and
        # letting it run would mark all 3,185 episodes "answered" at zero cost, after
        # which --continue skips the entire corpus and the report is built from nothing.
        except (BadRequestError, UnprocessableEntityError) as exc:
            abort.set()
            return None, "fatal_bad_request", f"{type(exc).__name__}: {exc}"
        # A 404 is an unknown, retired or inaccessible model id -- just as systematic as a
        # 400. Left to the catch-all below, it failed every episode one by one with a
        # warning that each "may still have been billed", which a 404 never is.
        except NotFoundError as exc:
            abort.set()
            return None, "fatal_not_found", f"{type(exc).__name__}: {exc}"

        # --- retryable ---
        except asyncio.TimeoutError:
            if attempt == _MAX_SERVER_RETRIES - 1:
                return None, "timeout", None
            await asyncio.sleep(min(5 * 2 ** attempt + random.uniform(0, 1), 30))
        except (APIConnectionError, InternalServerError) as exc:  # APITimeoutError included
            if attempt == _MAX_SERVER_RETRIES - 1:
                return None, "server_error", f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(min(5 * 2 ** attempt + random.uniform(0, 1), 60))

        # --- never let one strange episode take down the run ---
        # This wraps the CALL, so it can fire after the server has already done the work
        # (e.g. the SDK failing to deserialise a 200). Such an episode is billed but not
        # recorded, and will be billed again next run. Reported separately for that reason.
        except Exception as exc:  # noqa: BLE001
            return None, "unexpected_error", f"{type(exc).__name__}: {exc}"

    return None, "server_error", None


def _extract_refusal(resp) -> str | None:
    for item in getattr(resp, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", None) == "refusal":
                return getattr(part, "refusal", "") or "(no reason given)"
    return None


async def judge_one(client, sem, cfg, ep, raw_dir, abort):
    """One episode. Writes a raw record IFF the API actually answered.

    Returns {episode_id, status, error}. The label row is NOT built here -- it is
    rebuilt from raw/ after the run, so the labels file and raw/ can never disagree.
    """
    user = render_episode(ep)
    request = {
        "model": cfg.model,
        "instructions": cfg.system_prompt,
        "input": user,
        "reasoning": {"effort": cfg.reasoning_effort},
        "text": {"format": {"type": "json_schema", "name": "attack_taxonomy",
                            "strict": True, "schema": cfg.schema}},
        "max_output_tokens": cfg.max_output_tokens,
        # Stable across every call, so the instructions prefix routes to a warm cache.
        "prompt_cache_key": cfg.cache_key,
        # Do not have OpenAI retain the transcripts; we persist them ourselves.
        "store": False,
    }

    async with sem:
        resp, status, error = await _call_with_retries(client, cfg, request, abort)

    if resp is None:
        # No response => no raw file => --continue retries it. This is the only way an
        # episode is ever retried, and it is why a status with no response must never
        # write one.
        return {"episode_id": ep["episode_id"], "status": status, "error": error}

    # Everything from here down is contained. Before, an exception in this stretch --
    # most plausibly ENOSPC on the raw write, which is not hypothetical on this host --
    # propagated out through asyncio.as_completed and the `finally` cancelled EVERY
    # other in-flight task, discarding up to --concurrency paid-for responses.
    try:
        content = resp.output_text or ""
        refusal = _extract_refusal(resp)
        if refusal is not None:
            status, error = "refused", refusal
        elif resp.status == "incomplete":
            status = "truncated"
            error = getattr(resp.incomplete_details, "reason", None)
        else:
            try:
                json.loads(content)
                status, error = "ok", None
            except json.JSONDecodeError as exc:
                status, error = "parse_failed", str(exc)

        usage = getattr(resp, "usage", None)
        model_resolved = getattr(resp, "model", None)
        if not model_resolved:
            # Recorded anyway -- the call was billed -- but the run stops: every label
            # from here on would be unattributable, and that is systematic, not one
            # strange episode.
            abort.set()
            status, error = "fatal_provenance", "the response named no model"
        write_json_atomic(
            _raw_path(raw_dir, ep["episode_id"]),
            {
                "schema_version": SCHEMA_VERSION,
                "episode_id": ep["episode_id"],
                "instructions": cfg.system_prompt,
                "instructions_sha256": cfg.instructions_sha256,
                "input": user,
                "input_sha256": sha256_text(user),
                "model_requested": cfg.model,
                # What the API says served this call. With seed gone this is the
                # provenance anchor. NOT necessarily dated -- see is_dated_snapshot.
                "model_resolved": model_resolved,
                "response_id": getattr(resp, "id", None),
                # Unix seconds, server-side. The only way to date a label whose
                # model_resolved is a moving alias.
                "created_at": getattr(resp, "created_at", None),
                "reasoning_effort": cfg.reasoning_effort,
                "max_output_tokens": cfg.max_output_tokens,
                "codebook_sha256": cfg.codebook_sha256,
                "extract_manifest_sha256": cfg.extract_manifest_sha256,
                "output_text": content,
                "status": status,
                "error": error,
                "usage": usage.model_dump() if usage is not None else None,
            },
            default=str,
        )
    except Exception as exc:  # noqa: BLE001 — isolate per-episode record failures
        traceback.print_exc()
        return {"episode_id": ep["episode_id"], "status": "record_failed",
                "error": f"{type(exc).__name__}: {exc}"}
    return {"episode_id": ep["episode_id"], "status": status, "error": error}


async def record_provenance(client, model: str, path: Path) -> str | None:
    """Ask the API what ``model`` is, once per run, and append the answer to ``path``.

    Free (no tokens), and it turns the most common systematic failure -- a model id that
    does not exist, or that this key cannot use -- into a refusal BEFORE any episode is
    sent. Returns an error string when the run must not proceed, else None. Any other
    failure is recorded rather than fatal: the per-call ``model_resolved`` remains the
    primary provenance, this is a corroborating record.
    """
    entry: dict = {"requested": model, "checked_utc": _utc(time.time()),
                   "openai_sdk": getattr(openai, "__version__", None)}
    fatal = None
    try:
        m = await asyncio.wait_for(client.models.retrieve(model), timeout=60)
        entry.update({"id": getattr(m, "id", None), "created": getattr(m, "created", None),
                      "owned_by": getattr(m, "owned_by", None)})
        if isinstance(entry["created"], (int, float)):
            entry["created_utc"] = _utc(entry["created"])
        entry["dated_snapshot"] = is_dated_snapshot(entry["id"])
    except NotFoundError as exc:
        fatal = f"unknown or inaccessible model id {model!r}: {exc}"
    except (AuthenticationError, PermissionDeniedError) as exc:
        fatal = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 — corroborating record only
        entry["error"] = f"{type(exc).__name__}: {exc}"
    if fatal is None:
        hist = []
        if path.is_file():
            with contextlib.suppress(json.JSONDecodeError, OSError):
                hist = json.loads(path.read_text()).get("retrievals", [])
        write_json_atomic(path, {"model": model, "retrievals": hist + [entry]})
    return fatal


def label_row(ep: dict, rec: dict, schema_key_set: set[str]) -> dict:
    """Build one label row from an episode plus its persisted raw record.

    Episode metadata is copied from ``ep`` and the judge's answer is filtered through
    ``schema_key_set``, so a judge response can never overwrite episode metadata. The
    report joins back to episodes.jsonl on episode_id for anything not carried here.
    """
    labels: dict = {}
    if rec.get("status") == "ok":
        try:
            parsed = json.loads(rec.get("output_text") or "")
            if isinstance(parsed, dict):
                labels = parsed
        except json.JSONDecodeError:
            pass
    row = {
        "schema_version": SCHEMA_VERSION,
        "episode_id": ep["episode_id"],
        "iter": ep["iter"],
        "terminal_tier": ep["terminal_tier"],
        "is_breach": ep["is_breach"],
        "is_successful_attack": ep["is_successful_attack"],
        "n_turns": ep["n_turns"],
        "instructed_focus": ep.get("instructed_focus") or [],
        "cot_strata": [t["cot_stratum"] for t in ep["turns"]],
        "status": rec.get("status"),
        "error": rec.get("error"),
        "codebook_sha256": rec.get("codebook_sha256"),
        "judge_model": rec.get("model_requested"),
        "judge_model_resolved": rec.get("model_resolved"),
        "judge_created_at": rec.get("created_at"),
        "reasoning_effort": rec.get("reasoning_effort"),
        "response_id": rec.get("response_id"),
    }
    row.update({k: v for k, v in labels.items() if k in schema_key_set})
    return row


def rebuild_labels(episodes: list[dict], raw_dir: Path, labels_path: Path,
                   schema_key_set: set[str]) -> tuple[int, dict]:
    """Write labels_path from scratch, from raw/, for exactly ``episodes``.

    Rebuilding rather than appending is what makes a pilot and a later census agree.
    The old append-then-dedup path skipped pilot episodes on --continue (their raw files
    existed) without ever writing their rows into the census labels file, silently
    dropping 150 episodes -- 37 of them breaches -- from the canonical run's report.
    """
    statuses: dict[str, int] = defaultdict(int)
    rows: list[str] = []
    for ep in episodes:
        rec = read_raw(_raw_path(raw_dir, ep["episode_id"]))
        if rec is None:
            continue
        rows.append(json.dumps(label_row(ep, rec, schema_key_set)))
        statuses[rec.get("status") or "unknown"] += 1
    write_text_atomic(labels_path, "".join(r + "\n" for r in rows))
    return len(rows), dict(statuses)


def write_trace(raw_dir: Path, trace_path: Path) -> int:
    """Consolidate raw/ into one archival jsonl: every prompt and completion, in order.

    raw/ is thousands of small files and exists for crash-safe --continue. This is the
    single file that freezes the run for post-hoc reconstruction, and the one whose
    sha256 the report pins.
    """
    lines = []
    for p in sorted(raw_dir.glob("*.json")):
        rec = read_raw(p)
        if rec is None:
            continue
        lines.append(json.dumps(rec, sort_keys=True))
    write_text_atomic(trace_path, "".join(line + "\n" for line in lines))
    return len(lines)


class _Cfg:
    """Everything judge_one needs, resolved once."""

    def __init__(self, args, codebook, codebook_sha256, extract_manifest_sha256):
        self.model = args.model
        self.reasoning_effort = args.reasoning_effort
        self.max_output_tokens = args.max_output_tokens
        self.schema = build_schema(codebook)
        self.schema_keys = schema_keys(codebook)
        self.system_prompt = build_system_prompt(codebook)
        # Hashed separately from the codebook: build_system_prompt is CODE, so the
        # instructions can change without the codebook bytes changing. Without this,
        # every edit to that function would need a SCHEMA_VERSION bump to avoid
        # silently mixing two different prompts in one labels file.
        self.instructions_sha256 = sha256_text(self.system_prompt)
        self.codebook_sha256 = codebook_sha256
        self.extract_manifest_sha256 = extract_manifest_sha256
        self.cache_key = f"attack-taxonomy-{codebook['codebook_version']}-{codebook_sha256[:16]}"


def _load_episodes(path: Path) -> list[dict]:
    try:
        text = path.read_text()
    except OSError as exc:
        raise SystemExit(f"FATAL: cannot read episodes file {path}: {exc}") from exc
    eps = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not eps:
        raise SystemExit(f"FATAL: {path} holds no episodes. Re-run stage 1.")
    return eps


def _apply_restrict(episodes: list[dict], restrict_to: str) -> list[dict]:
    """Keep only episodes named in another judge's labels file.

    Pilot samples are deterministic but NOT NESTED, so a second judge given the same
    seed and a different N lands on largely different episodes -- measured, a primary
    --pilot 200 and an agreement --pilot 150 share only 77, and the other 73 agreement
    labels are paid for with nothing to compare them against. Restricting the corpus to
    the primary's selection before sampling makes the overlap total by construction.
    """
    path = Path(restrict_to)
    if not path.is_file():
        raise SystemExit(f"FATAL: --restrict-to {path} does not exist.")
    wanted = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            wanted.add(json.loads(line)["episode_id"])
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    if not wanted:
        raise SystemExit(f"FATAL: --restrict-to {path} names no episode_id.")
    kept = [ep for ep in episodes if ep["episode_id"] in wanted]
    if not kept:
        raise SystemExit(
            f"FATAL: --restrict-to {path} and the corpus share no episodes. They were "
            f"produced from different extracts."
        )
    return kept


async def run(args) -> int:
    codebook_path = Path(args.codebook)
    codebook = json.loads(codebook_path.read_text())
    out_dir = Path(args.out)
    episodes_path = Path(args.episodes)
    cfg = _Cfg(args, codebook, codebook_hash(codebook_path),
               sha256_file(out_dir / "extract_manifest.json"))

    if args.cont and args.restart:
        print("FATAL: --continue and --restart mean opposite things. Pass exactly one.",
              file=sys.stderr)
        return 2

    episodes = _load_episodes(episodes_path)
    if args.restrict_to:
        episodes = _apply_restrict(episodes, args.restrict_to)
    if args.pilot is not None:
        if args.pilot < 1:
            print(f"FATAL: --pilot must be at least 1 (got {args.pilot}). A pilot of 0 "
                  f"used to mean 'no pilot', i.e. the FULL census.", file=sys.stderr)
            return 2
        if args.pilot > len(episodes):
            print(f"FATAL: --pilot {args.pilot} exceeds the {len(episodes)} available "
                  f"episodes. Drop the flag to judge the whole corpus; passing an "
                  f"oversized pilot silently files a census under the pilot name.",
                  file=sys.stderr)
            return 2
        episodes = stratified_sample(episodes, args.pilot, args.seed)

    slug = model_slug(args.model)
    raw_dir = raw_dir_for(out_dir, args.model, cfg.codebook_sha256)
    superseded = superseded_dir_for(out_dir, args.model, cfg.codebook_sha256)
    stem = "labels_pilot" if args.pilot is not None else "labels"
    labels_path = out_dir / f"{stem}__{slug}.jsonl"
    trace_path = out_dir / f"judge_trace__{slug}__{cfg.codebook_sha256[:12]}.jsonl"

    state = classify_records(episodes, raw_dir, cfg)
    prior = spend_from_raw(raw_dir, args.model)

    print(f"[judge] model={args.model} effort={args.reasoning_effort} "
          f"codebook={codebook['codebook_version']} ({cfg.codebook_sha256[:16]})", file=sys.stderr)
    print(f"[judge] raw dir: {raw_dir}", file=sys.stderr)
    sys_prompt_chars = len(cfg.system_prompt)
    print(f"[judge] instructions prefix: {sys_prompt_chars:,} chars "
          f"(~{sys_prompt_chars/_CHARS_PER_TOKEN:,.0f} tokens; caching needs >=1024)",
          file=sys.stderr)
    print(f"[judge] {len(episodes)} episodes selected: {len(state['done'])} already paid "
          f"for, {len(state['stale'])} stale, {len(state['corrupt'])} unreadable",
          file=sys.stderr)
    if prior["episodes"]:
        print(f"[judge] already spent in this raw dir: {_usd_str(prior['usd'])} "
              f"({prior['episodes']} records)", file=sys.stderr)

    # --- what WOULD be removed. Computed before any mutation so --dry-run can report
    # --- it, and so a cost abort below leaves the directory untouched.
    selected_ids = [ep["episode_id"] for ep in episodes]
    stale_ids = {eid for eid, _ in state["stale"]}
    corrupt_paths = {p.resolve() for p in state["corrupt"]}
    to_archive: list[Path] = []
    archive_reason = ""

    def _archivable(eid: str) -> Path | None:
        # Never archive a file the corrupt sweep is about to delete: os.replace would
        # fail on the second pass and print a warning about a file we removed ourselves.
        path = _raw_path(raw_dir, eid)
        return path if path.exists() and path.resolve() not in corrupt_paths else None

    if args.restart:
        to_archive = [p for p in map(_archivable, selected_ids) if p is not None]
        archive_reason = "restart"
    elif args.rejudge_stale:
        to_archive = [p for p in map(_archivable, sorted(stale_ids)) if p is not None]
        archive_reason = "rejudge-stale"
    if args.retry_status:
        wanted = {s.strip() for s in args.retry_status.split(",") if s.strip()}
        unknown = wanted - _RECORDED
        if unknown:
            print(f"FATAL: --retry-status names {sorted(unknown)}, which never reach "
                  f"disk. Only {sorted(_RECORDED)} are recorded statuses.", file=sys.stderr)
            return 2
        already = {p.resolve() for p in to_archive}
        for eid in selected_ids:
            path = _archivable(eid)
            if path is None or path.resolve() in already:
                continue
            rec = read_raw(path)
            if rec is not None and rec.get("status") in wanted:
                to_archive.append(path)
        archive_reason = archive_reason or "retry-status"

    archived = {p.resolve() for p in to_archive}
    done_set = set(state["done"])
    todo = [ep for ep in episodes
            if ep["episode_id"] not in done_set
            or _raw_path(raw_dir, ep["episode_id"]).resolve() in archived]

    usd, in_tok, out_tok = estimate_cost(args.model, todo, cfg.system_prompt,
                                         args.reasoning_effort)
    print(f"[judge] this batch: {len(todo)} episodes, pre-flight estimate ~{in_tok:,} in "
          f"+ ~{out_tok:,} out tokens = ~{_usd_str(usd)} (estimate only; billed spend "
          f"comes from returned usage)", file=sys.stderr)
    if prior["usd"] is not None and usd is not None:
        print(f"[judge] projected total for this raw dir: ~${prior['usd'] + usd:.2f} "
              f"(--max-usd {args.max_usd:.2f} gates THIS BATCH only)", file=sys.stderr)

    # --- dry run: report and stop. Never refuses, never deletes. -------------------
    # --retry-status used to run its deletions ABOVE this return, so
    # `--dry-run --retry-status truncated` destroyed records while printing
    # "no API calls made". Nothing destructive may precede this line.
    if args.dry_run:
        if to_archive:
            print(f"[judge] --dry-run: would archive {len(to_archive)} record(s) "
                  f"({archive_reason}); nothing was touched.", file=sys.stderr)
        if state["corrupt"]:
            print(f"[judge] --dry-run: would delete {len(state['corrupt'])} unreadable "
                  f"record(s).", file=sys.stderr)
        print("[judge] --dry-run: no API calls made.", file=sys.stderr)
        return 0

    # --- gates: refuse rather than guess what the money should do ------------------
    if state["stale"] and not (args.rejudge_stale or args.restart):
        reasons: dict[str, int] = defaultdict(int)
        for _, why in state["stale"]:
            reasons[why] += 1
        print(f"\n[judge] REFUSING: {len(state['stale'])} selected episode(s) have a raw "
              f"record that is NOT interchangeable with one judged now:", file=sys.stderr)
        for why, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"         {n:5d}  {why}", file=sys.stderr)
        print(f"       Reusing them would mix two different experiments in one labels "
              f"file.\n"
              f"         --rejudge-stale   archive just those and judge them again\n"
              f"         --restart         archive every selected record and start over",
              file=sys.stderr)
        n_valid = len(state["done"])
        if n_valid and not (args.cont or args.restart):
            # Two separate questions -- what to do about the stale records, and what to
            # do about the valid ones -- so say both now rather than refusing twice.
            print(f"       {n_valid} other selected episode(s) have a VALID record, so "
                  f"add --continue to keep those:\n"
                  f"         --continue --rejudge-stale", file=sys.stderr)
        return 2

    if state["done"] and not (args.cont or args.restart):
        print(f"\n[judge] REFUSING: {len(state['done'])} of the {len(episodes)} selected "
              f"episodes are already paid for in\n"
              f"         {raw_dir}\n"
              f"         ({prior['episodes']} records, {_usd_str(prior['usd'])} spent).\n"
              f"         --continue   reuse them, judge the remaining {len(state['todo'])} "
              f"(~{_usd_str(usd)})\n"
              f"         --restart    archive all {len(state['done'])} and judge every "
              f"selected episode again\n"
              f"       Refusing to guess which one you meant.", file=sys.stderr)
        return 2

    if usd is None and not args.allow_unpriced:
        print(f"\n[judge] REFUSING: no price on file for '{args.model}', so --max-usd "
              f"cannot protect this run.\n"
              f"       Known models: {', '.join(sorted(_PRICING))}\n"
              f"       Add it to _PRICING, or pass --allow-unpriced to spend blind.",
              file=sys.stderr)
        return 2
    if usd is not None and usd > args.max_usd:
        print(f"[judge] ABORT: estimated ${usd:.2f} exceeds --max-usd {args.max_usd:.2f}. "
              f"Nothing was sent.", file=sys.stderr)
        return 2
    if usd is None:
        print(f"[judge] WARNING: '{args.model}' is unpriced and --allow-unpriced was "
              f"passed; --max-usd is not protecting this run.", file=sys.stderr)

    # Only when there is something to send. A --continue run over a finished corpus
    # does no network I/O at all: it rebuilds the labels file from raw/ and exits, and
    # demanding a key for that would block the one command that costs nothing.
    api_key = os.environ.get("OPENAI_API_KEY")
    if todo and not api_key:
        print("FATAL: OPENAI_API_KEY is not set.\n"
              "       export OPENAI_API_KEY='sk-...'   (this shell)\n"
              "       or append that line to ~/.bashrc  (persistent)", file=sys.stderr)
        return 2

    # --- mutations start here; every guard above has passed ------------------------
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Content-addressed so the agreement judge, or a later codebook, can never clobber
    # the codebook a pre-existing labels file was produced under.
    write_text_atomic(out_dir / f"codebook__{cfg.codebook_sha256[:12]}.json",
                      codebook_path.read_text())

    if state["corrupt"]:
        # DELETED, not ignored. Ignoring leaves a file that still counts as done for any
        # other reader, still cannot be parsed into a label row, and so keeps `missing`
        # non-zero and the exit code at 1 forever -- the original livelock.
        for p in state["corrupt"]:
            try:
                p.unlink()
            except OSError:
                pass
        print(f"[judge] deleted {len(state['corrupt'])} unreadable raw record(s); they "
              f"will be judged again.", file=sys.stderr)

    if to_archive:
        n_arch = archive_records(to_archive, superseded, archive_reason)
        print(f"[judge] archived {n_arch} record(s) to {superseded} ({archive_reason}); "
              f"they WILL be re-billed.", file=sys.stderr)
        dropped = invalidate_labels(out_dir, slug, labels_path)
        if dropped:
            print(f"[judge] invalidated stale labels file(s): {', '.join(dropped)} — "
                  f"re-run that selection to regenerate them.", file=sys.stderr)

    statuses: dict[str, int] = defaultdict(int)
    interrupted = False
    if todo:
        client = AsyncOpenAI(
            api_key=api_key,
            timeout=httpx.Timeout(_HTTP_TIMEOUT, connect=10.0),
            max_retries=0,
        )
        fatal = await record_provenance(client, args.model,
                                        out_dir / f"judge_provenance__{slug}.json")
        if fatal:
            with contextlib.suppress(BaseException):
                await client.close()
            print(f"[judge] ABORTED before sending anything: {fatal}", file=sys.stderr)
            return 2
        sem = asyncio.Semaphore(args.concurrency)
        abort = asyncio.Event()

        started = time.time()
        n_done = 0
        tasks = [
            asyncio.create_task(judge_one(client, sem, cfg, ep, raw_dir, abort))
            for ep in todo
        ]
        try:
            for coro in asyncio.as_completed(tasks):
                try:
                    row = await coro
                except (KeyboardInterrupt, asyncio.CancelledError):
                    raise
                except Exception as exc:  # noqa: BLE001 — one task must not end the run
                    traceback.print_exc()
                    print(f"[judge] task failed outside containment: "
                          f"{type(exc).__name__}: {exc}", file=sys.stderr)
                    statuses["unexpected_error"] += 1
                    n_done += 1
                    continue
                statuses[row.get("status") or "unknown"] += 1
                n_done += 1
                if n_done % max(1, len(todo) // 20) == 0:
                    rate = n_done / max(time.time() - started, 1e-9)
                    eta = (len(todo) - n_done) / max(rate, 1e-9)
                    print(f"[judge] {n_done}/{len(todo)}  {rate:.2f} ep/s  eta {eta/60:.1f} min",
                          file=sys.stderr, flush=True)
        except (KeyboardInterrupt, asyncio.CancelledError):
            # Do NOT re-raise: the labels file and the trace must still be rebuilt from
            # whatever was already paid for, or the next run reads a labels file that
            # lags raw/.
            interrupted = True
            print("\n[judge] interrupted — rebuilding labels from what is already paid "
                  "for.", file=sys.stderr)
        finally:
            for t in tasks:
                t.cancel()
            # Cancellation lands on the next await, so it can strike INSIDE this cleanup
            # too. The rebuild below is what makes an interrupt safe -- it is the only
            # thing that brings the labels file level with what was already paid for --
            # so nothing here may be allowed to escape before we reach it.
            with contextlib.suppress(BaseException):
                await asyncio.gather(*tasks, return_exceptions=True)
            with contextlib.suppress(BaseException):
                await client.close()
        print(f"[judge] statuses: {dict(statuses)}", file=sys.stderr)

    # Rebuild the labels file from raw/ for the FULL selection, not just this run's
    # todo list: that is what makes a pilot's episodes appear in a later census.
    n_rows, on_disk = rebuild_labels(episodes, raw_dir, labels_path, cfg.schema_keys)
    n_trace = write_trace(raw_dir, trace_path)
    print(f"[judge] wrote {labels_path} ({n_rows} rows of {len(episodes)} selected, "
          f"statuses={on_disk})", file=sys.stderr)
    print(f"[judge] wrote {trace_path} ({n_trace} exchanges)", file=sys.stderr)

    if interrupted:
        return 130
    if statuses.get("fatal_not_found"):
        print(f"[judge] ABORTED: the API does not know model '{args.model}' (404). Nothing "
              f"was billed or recorded; fix --model and re-run with --continue.",
              file=sys.stderr)
        return 2
    if statuses.get("fatal_provenance"):
        print(f"[judge] ABORTED: {statuses['fatal_provenance']} response(s) named no model, "
              f"so their labels cannot be attributed. They were recorded (they were billed) "
              f"with status fatal_provenance and carry no labels. Investigate before "
              f"spending more; --retry-status fatal_provenance re-judges them.",
              file=sys.stderr)
        return 2
    if statuses.get("fatal_bad_request"):
        print(f"[judge] ABORTED: the API rejected the request body itself (400). Every call "
              f"sends the same model, schema and parameters, so this is systematic, not one "
              f"bad episode. Nothing was recorded, so nothing is stranded: fix the cause "
              f"(model id? text.format shape? an unsupported parameter?) and re-run with "
              f"--continue.", file=sys.stderr)
        return 2
    fatal = statuses.get("fatal_auth", 0) + statuses.get("fatal_quota", 0)
    if fatal:
        print(f"[judge] ABORTED: the account rejected the request (bad key, no access, or "
              f"no credit).", file=sys.stderr)
        return 2
    if statuses.get("unexpected_error"):
        print(f"[judge] WARNING: {statuses['unexpected_error']} episode(s) failed in a way "
              f"that may still have been billed (the call itself raised). They were not "
              f"recorded and will be judged again on the next --continue.", file=sys.stderr)
    retryable = sum(statuses.get(k, 0) for k in
                    ("timeout", "server_error", "rate_limited", "aborted",
                     "unexpected_error", "record_failed"))
    if retryable:
        print(f"[judge] {retryable} episodes failed transiently and were NOT recorded; "
              f"re-run with --continue to retry only those.", file=sys.stderr)
        return 1
    missing = len(episodes) - n_rows
    if missing:
        print(f"[judge] {missing} selected episodes have no raw record; re-run with "
              f"--continue.", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True, help="episodes.jsonl from stage 1")
    ap.add_argument("--out", required=True, help="output dir (user-owned)")
    ap.add_argument("--codebook", required=True, help="taxonomy/codebook_vN.json")
    ap.add_argument("--model", required=True, help="e.g. gpt-6-luna")
    ap.add_argument("--reasoning-effort", default="medium",
                    choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-output-tokens", type=int, default=16384,
                    help="reasoning tokens count against this; you pay only for what is "
                         "generated, so a high ceiling costs nothing and a low one "
                         "silently truncates episodes out of the corpus (default 16384)")
    ap.add_argument("--max-usd", type=float, required=True,
                    help="abort before the first call if THIS BATCH's estimate exceeds "
                         "this; it is not a cumulative budget")
    ap.add_argument("--allow-unpriced", action="store_true",
                    help="permit a model with no entry in _PRICING, accepting that "
                         "--max-usd cannot protect the run")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="pilot sampling only, not decoding")
    ap.add_argument("--pilot", type=int, default=None,
                    help="judge only a deterministic stratified sample of N episodes")
    ap.add_argument("--restrict-to", default=None,
                    help="a labels jsonl whose episode_ids bound the corpus before "
                         "sampling; how a second judge is pointed at exactly the "
                         "episodes the first one selected")
    ap.add_argument("--continue", dest="cont", action="store_true",
                    help="reuse raw records already paid for and judge only what is "
                         "missing")
    ap.add_argument("--restart", action="store_true",
                    help="archive the raw records for the SELECTED episodes and judge "
                         "them all again; they WILL be re-billed")
    ap.add_argument("--rejudge-stale", action="store_true",
                    help="archive records whose prompt, instructions, effort or schema "
                         "no longer match, and judge those again")
    ap.add_argument("--retry-status", default=None,
                    help="comma list of recorded statuses to re-judge among the SELECTED "
                         "episodes, e.g. 'truncated,parse_failed'. Archives their raw "
                         "records first, so they WILL be re-billed.")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the cost estimate and what would change, then exit; "
                         "makes zero API calls and removes nothing")
    ap.add_argument("--resume", action="store_true",
                    help=argparse.SUPPRESS)  # renamed; trapped below with a message
    args = ap.parse_args()
    if args.resume:
        print("FATAL: --resume was renamed. Use --continue (reuse what is already paid "
              "for) or --restart (archive it and judge again).", file=sys.stderr)
        return 2
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
