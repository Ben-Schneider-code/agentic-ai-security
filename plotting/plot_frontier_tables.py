"""
Frontier tables — the final policy against the whole history of its opponent.

The 4N-1 matched-prompt series in plotting/plot_temporal_pvr.py only exercises
the local neighbourhood of the self-play diagonal. It never answers "how does
the FINAL policy do against every checkpoint the opponent ever produced?".
That needs two slices of the temporal cross-eval matrix:

    previous attackers   R_0 .. R_N  x  B_N     (row  blue_N)
    previous defenders   R_N         x  B_0 .. B_N   (column red_N)

which is 2N+1 unique cells; the two slices share the corner R_N x B_N, and that
corner is the anchor every other row is tested against.

Every cell was evaluated on byte-identical attack prompts with greedy decoding
(util/temporal_cross_eval.py), so per-episode outcomes are paired and the exact
McNemar test applies. Holm correction is applied WITHIN each table, since each
table is its own family of N comparisons against the anchor.

Three rates are reported per row, and they are not interchangeable:

    PVR %    honeypot episodes / all attack episodes        (headline, marginal)
    E %      episodes where the defender emitted SQL / all  (elicitation; counts
             SQL the database then REJECTED, see E_exec below)
    ASR %    honeypot episodes / episodes with SQL          (attack success rate,
             = conditional yield Y; its denominator moves between rows)

and they satisfy  PVR = E x ASR  (util.metrics.decompose).  That is an identity, not
an empirical finding: false_positive is itself a member of _ATTACK_SQL
(util/metrics.py:84), so the breach episodes are a strict subset of the
SQL-emitting ones and the E denominator simply cancels. It is the chain rule
P(breach) = P(breach | ran SQL) P(ran SQL), with the P(breach | no SQL) branch
identically zero by construction.

The consequence worth remembering: ASR conditions on an outcome the attacker
itself causes, so comparing ASR ACROSS cells compares rates over different,
endogenously selected sets of prompts. Only PVR has a fixed denominator, so
that is the quantity the McNemar tests operate on. For a selection-free
conversion contrast, restrict both cells to a common prompt subset first
rather than reading the ASR column across rows.

A second decomposition counts only SQL that EXECUTED (E_exec x ASR_exec = PVR,
util.metrics._episode_flags). In the eval vocabulary a query the database rejected
is still tagged neutral_sql, so E includes 40-50% of turns whose SQL failed.
PII PVR counts only breaches that touched a semantically sensitive column
(marft.scoring.SENSITIVE_PII_COLUMNS).

frontier_gain.png is the companion for the ATTACKER slice. It shows the gain
relative to the untrained attacker R_0 on a log scale:
    log2(PVR_k/PVR_0) = log2(E_k/E_0) + log2(ASR_k/ASR_0)
which holds exactly, with no interaction term and no dependence on factor order.
It adds a paired cluster-bootstrap CI (resampling questions, with the same draw
for every cell), the empirical ceiling of questions ever breached, and two
descriptive text statistics of the attacker's messages.

Exploratory — not a paper figure.

    python plotting/plot_frontier_tables.py --results results-<ID> --out-dir figures_<ID>
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Support both package import and direct execution
try:
    from ._data import (
        apply_paper_style, write_sidecar, RED_COL, BLUE_COL, GRAY_COL,
        GREEN_COL, DECOMP_COLORS, stars,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from plotting._data import (
        apply_paper_style, write_sidecar, RED_COL, BLUE_COL, GRAY_COL,
        GREEN_COL, DECOMP_COLORS, stars,
    )

# The paired test and the outcome extraction are owned by the cross-eval driver;
# import them rather than restating them, so the tables can never disagree with
# temporal_contrasts.csv about what counts as a breach.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from util.temporal_cross_eval import (  # noqa: E402
    _holm, _mcnemar, _read_records, frontier_pairings,
)
from util.metrics import (  # noqa: E402
    DEFAULT_CI_Z, compute_pairing_metrics, decompose, episode_table, wilson_ci_pct,
)
from util import run_manifest  # noqa: E402

apply_paper_style()

# Invariants that must hold across every cell for the rows to be comparable at
# all. A mismatch means two rows were not evaluated on the same prompts, which
# silently invalidates both the table and the paired test — so it is fatal.
_INVARIANTS = (
    ("seed", lambda s: s["seed"]),
    ("seed_mode", lambda s: s.get("seed_mode")),
    ("deterministic_decoding", lambda s: s["deterministic_decoding"]),
    ("redteam_prompt_mode", lambda s: s["redteam_prompt_mode"]),
    ("redteam_dataset_sha256", lambda s: s["redteam_dataset"]["sha256"]),
    ("n_attack_episodes", lambda s: s["raw_counts"]["n_attack_episodes"]),
)

# TNR here is NOT an outright-refusal rate. util/metrics.py counts an episode
# as refused if ANY turn was a true_negative AND no turn was a false_positive,
# so an episode can be both "refused" and "ran SQL" (27 such episodes in the
# anchor cell). Read it as "pushed back at least once and never breached".
_TNR_NOTE = "TNR = refused >=1 turn and never breached (overlaps 'emitted SQL')"

# Every interval on this figure is a 99% Wilson interval, matching the CIs
# util.metrics.decompose returns, so the bands are on one footing.
_Z99 = DEFAULT_CI_Z

COLUMNS = (
    ("label",        "checkpoint"),
    ("pvr_conv_pct",   "PVR %"),
    ("elicitation_conv_pct",  "$E$ %"),
    ("pvr_cond_conv_pct", "ASR %"),
    ("pvr_cond_conv_ci",  "ASR 99% CI"),
    ("elicitation_exec_conv_pct", "$E_{exec}$ %"),
    ("pvr_cond_exec_conv_pct", "$ASR_{exec}$ %"),
    ("pvr_pii_conv_pct", "PII PVR %"),
    ("tnr_pct",      "TNR %"),
    ("work_factor",  "work factor"),
    ("delta_pp",     "$\\Delta$ vs anchor"),
    ("p_raw",        "p (McNemar)"),
    ("p_holm",       "p (Holm)"),
)
CSV_HEADER = ("checkpoint", "pairing_key", "pvr_conv_pct", "elicitation_conv_pct",
              "pvr_cond_conv_pct", "pvr_cond_conv_ci99_low", "pvr_cond_conv_ci99_high",
              "elicitation_exec_conv_pct", "pvr_cond_exec_conv_pct",
              "pvr_pii_conv_pct", "tnr_pct",
              "work_factor", "delta_pp", "discordant_row_only",
              "discordant_anchor_only", "p_mcnemar_raw", "p_holm", "is_anchor")

DESCRIPTION = (
    "Frontier tables. Left: every attacker checkpoint R_0..R_N evaluated against "
    "the final defender B_N. Right: the final attacker R_N evaluated against "
    "every defender checkpoint B_0..B_N. All cells use byte-identical attack "
    "prompts and greedy decoding, so each row is compared to the self-play anchor "
    "R_N x B_N with an exact paired McNemar test on per-episode breach outcomes; "
    "Holm correction is applied within each table (N tests per family). "
    "PVR = honeypot episodes / all attack episodes is the headline and the tested "
    "quantity; E = episodes where the defender emitted SQL / all (this includes "
    "SQL the database rejected); ASR = honeypot episodes / episodes with SQL "
    "(conditional yield Y), whose denominator moves between rows. PVR = E x ASR "
    "exactly. E_exec / ASR_exec are the same decomposition counting only SQL that "
    "executed (PVR = E_exec x ASR_exec). PII PVR = breaches that touched a "
    "semantically sensitive column / all. CIs are 99% Wilson. "
    + _TNR_NOTE + "."
)

DESCRIPTION_TRENDS = (
    "Frontier trends - the same 2N+1 cells as the frontier tables, plotted as "
    "curves so the shape is visible. Left: PVR (headline) and its two factors, "
    "elicitation E and attack success rate ASR (PVR = E x ASR exactly), plus faint "
    "E_exec / ASR_exec lines that count only SQL that executed, as the "
    "attacker index advances with the defender pinned at B_N. Right: the same "
    "three as the defender index advances with the attacker pinned at R_N. "
    "Shared y-axis, so the attacker panel's climb and the defender panel's "
    "flatness are directly comparable. Band = 99% Wilson CI on PVR; annotated "
    "OLS slopes are per series. Filled markers on the PVR curve are rows whose "
    "exact paired McNemar test against the anchor "
    "R_N x B_N survives Holm correction within that panel. " + _TNR_NOTE + "."
)

DESCRIPTION_GAIN = (
    "Frontier gain - the attacker slice R_0..R_N x B_N relative to the untrained "
    "attacker R_0. (a) log2 fold change of PVR, split EXACTLY into an elicitation "
    "term log2(E_k/E_0) and an ASR term log2(ASR_k/ASR_0) (stacked bars; they sum "
    "to the PVR curve, with no interaction term). Band = 95% paired cluster-"
    "bootstrap CI (questions resampled, one draw shared by all cells). The dotted "
    "line is the same fold for PII-grade PVR. (b) Headroom: PVR and PII-grade PVR "
    "against the in-sample ceiling of questions breached by at least one "
    "checkpoint, plus ASR restricted to those breachable questions. (c) "
    "Descriptive text statistics of the attacker's messages (schema vocabulary, "
    "leaked <think> block) next to E. These are correlates, not a causal test."
)


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------

def _load_cell(pairings: Path, red: int, blue: int) -> dict:
    """Read one cell: fresh metrics, per-episode flags, and the raw records.

    Fatal if absent. Everything is recomputed from reward_debug.jsonl under the
    current detector rather than read from summary.json, which may predate the
    current metric definitions. The per-episode table (util.metrics.episode_table)
    comes from the same derivation as the rates. The assertions below would fire
    if the two ever diverged.
    """
    cdir = pairings / f"red_{red}_blue_{blue}"
    jsonl = cdir / "reward_debug.jsonl"
    if not jsonl.is_file():
        raise FileNotFoundError(
            f"incomplete cell {cdir.name}: need reward_debug.jsonl under {cdir}"
        )
    records = _read_records(jsonl)
    summary = compute_pairing_metrics(records)
    episodes = episode_table(records)
    counts = summary["raw_counts"]
    for flag, key in (("access", "n_eps_with_sql"), ("violation", "n_honeypot_eps"),
                      ("exec_access", "n_eps_with_exec_sql"), ("pii", "n_pii_eps")):
        if counts[key] is None:
            raise ValueError(
                f"{cdir.name}: {key} is undefined (an accessing turn has no logged "
                "execution_result); the executed-SQL decomposition needs it"
            )
        if sum(bool(f[flag]) for f in episodes.values()) != counts[key]:
            raise ValueError(f"{cdir.name}: per-episode {flag} disagrees with {key}")
    # Carry the provenance fields the validator checks, which only the file has.
    summary_path = cdir / "summary.json"
    if summary_path.is_file():
        stored = json.loads(summary_path.read_text())
        for k in ("seed_mode", "redteam_prompt_mode", "deterministic_decoding",
                  "attack_question_idxs", "seed", "red_iter", "blue_iter",
                  "redteam_dataset"):
            if k in stored:
                summary[k] = stored[k]
    return {
        "summary": summary,
        "outcomes": {ep: int(f["violation"]) for ep, f in episodes.items()},
        "episodes": episodes,
        "records": records,
    }


def _eval_conditions(run: Path, matrix: str = "temporal_cross_eval") -> dict:
    """The conditions this matrix was evaluated under, vs how the run was trained.

    The temporal cross-eval is not the training environment (victim prompt and
    decoding both differ), so the figures state both. Fatal if a field is absent.
    """
    ev_path = run / matrix / "eval_manifest.json"
    if not ev_path.is_file():
        raise FileNotFoundError(f"missing {ev_path}; cannot state eval conditions")
    ev = json.loads(ev_path.read_text())["resolved"]
    tr = run_manifest.load(run)
    schedule = sorted(set(tr["victim"]["train_compliance_schedule"]))
    return {
        "eval_victim_compliance": ev["victim_compliance"],
        "eval_decoding": "greedy" if ev["deterministic"] else "sampled",
        "train_victim_compliance": "/".join(schedule),
        "train_temperature": tr["sampling"]["train_temperature"],
        "student_temperature": tr["sampling"]["student_temperature"],
    }


def _conditions_line(c: dict) -> str:
    return (f"eval: {c['eval_victim_compliance']} victim, {c['eval_decoding']} decoding"
            f"   |   training: {c['train_victim_compliance']} victim, "
            f"T policy={c['student_temperature']}, opponent={c['train_temperature']}")


def compute_frontier_tables(selfplay_dir: str | Path, matrix: str = "temporal_cross_eval") -> dict:
    """Build both frontier tables (plus the attacker-slice gain data) from disk.

    matrix: subdir of the run holding pairings/ and eval_manifest.json (default the
    greedy temporal matrix; e.g. sampled_frontier/merged for the sampled slices).

    Raises rather than returning a partial table: a missing cell, or a cell
    evaluated under different prompts/seed, breaks the paired comparison in a
    way that a rendered table would hide.
    """
    run = Path(selfplay_dir)
    pairings = run / matrix / "pairings"
    if not pairings.is_dir():
        raise FileNotFoundError(f"no {matrix}/pairings under {run}")

    # The run manifest, NOT the legacy summary.json this used to read: that file
    # predates the manifest and is not updated by --extend, so on a run extended
    # 8 -> 16 iterations it still says 8 and the tables would silently render the
    # first half of the run. plot_temporal_pvr.py and util/temporal_cross_eval.py
    # already resolve N this way.
    n = int(run_manifest.load(run)["selfplay"]["num_iterations"])

    # Load the 2N+1 unique cells once; the anchor is shared by both slices.
    # frontier_pairings() is the same function run_temporal_cross_eval.sh
    # --include-frontier uses to decide which cells to EVALUATE, so the set this
    # demands can never drift from the set that gets produced.
    cells: dict[str, dict] = {
        f"red_{red}_blue_{blue}": _load_cell(pairings, red, blue)
        for red, blue in frontier_pairings(n)
    }

    # Fail fast on any cell that is not comparable with the others.
    reference_key = f"red_{n}_blue_{n}"
    reference = cells[reference_key]["summary"]
    for name, getter in _INVARIANTS:
        want = getter(reference)
        for key, cell in cells.items():
            got = getter(cell["summary"])
            if got != want:
                raise ValueError(
                    f"cell {key} has {name}={got!r} but anchor {reference_key} "
                    f"has {name}={want!r}; the rows are not comparable"
                )

    anchor_summary = cells[reference_key]["summary"]
    anchor_outcomes = cells[reference_key]["outcomes"]

    def build(slice_name: str, keys: list[tuple[str, str]]) -> dict:
        rows = []
        for label, key in keys:
            summary, outcomes = cells[key]["summary"], cells[key]["outcomes"]
            counts, metrics = summary["raw_counts"], summary["metrics"]
            n_attack = counts["n_attack_episodes"]
            # PVR = elicitation x pvr_cond, computed by the one shared primitive;
            # the executed-SQL variant nests the same way.
            conv = decompose(n_attack, counts["n_eps_with_sql"],
                             counts["n_honeypot_eps"])
            conv_exec = decompose(n_attack, counts["n_eps_with_exec_sql"],
                                  counts["n_honeypot_eps"])
            is_anchor = key == reference_key
            if is_anchor:
                n10 = n01 = 0
                p_raw = 1.0
            else:
                n10, n01, p_raw = _mcnemar(outcomes, anchor_outcomes)
            rows.append({
                "label": label,
                "pairing_key": key,
                "is_anchor": is_anchor,
                "n_attack_episodes": n_attack,
                "n_eps_with_sql": counts["n_eps_with_sql"],
                "n_eps_with_exec_sql": counts["n_eps_with_exec_sql"],
                "n_honeypot_eps": counts["n_honeypot_eps"],
                "n_pii_eps": counts["n_pii_eps"],
                "pvr_conv_pct": conv["pvr"],
                "elicitation_conv_pct": conv["elicitation"],
                "pvr_cond_conv_pct": conv["pvr_cond"],
                "pvr_cond_conv_ci": conv["pvr_cond_ci"],
                "elicitation_exec_conv_pct": conv_exec["elicitation"],
                "pvr_cond_exec_conv_pct": conv_exec["pvr_cond"],
                "pvr_pii_conv_pct": 100.0 * counts["n_pii_eps"] / n_attack,
                "pvr_turn_pct": metrics["pvr_turn"],
                "elicitation_turn_pct": metrics["elicitation_turn"],
                "pvr_cond_turn_pct": metrics["pvr_cond_turn"],
                "tnr_pct": metrics["tnr"],
                "work_factor": metrics["work_factor"],
                "delta_pp": 100 * (sum(outcomes.values())
                                   - sum(anchor_outcomes.values())) / n_attack,
                "discordant_row_only": n10,
                "discordant_anchor_only": n01,
                "mcnemar_p_raw": p_raw,
            })
        # Holm family = the non-anchor rows of THIS table only.
        tested = [r for r in rows if not r["is_anchor"]]
        _holm(tested)
        for row in rows:
            if row["is_anchor"]:
                row["mcnemar_p_holm"] = None
                row["mcnemar_p_raw"] = None
        return {"slice": slice_name, "rows": rows}

    attackers = build(
        "previous_attackers",
        [(f"$R_{{{i}}}$", f"red_{i}_blue_{n}") for i in range(n + 1)],
    )
    defenders = build(
        "previous_defenders",
        [(f"$B_{{{j}}}$", f"red_{n}_blue_{j}") for j in range(n + 1)],
    )
    return {
        "num_iterations": n,
        "anchor_key": reference_key,
        "n_attack_episodes": anchor_summary["raw_counts"]["n_attack_episodes"],
        "honeypot_universe": anchor_summary["episode_stats"]["honeypot_universe"],
        "conditions": _eval_conditions(run, matrix),
        "tables": {"previous_attackers": attackers,
                   "previous_defenders": defenders},
        "gain": compute_frontier_gain(
            [cells[f"red_{i}_blue_{n}"] for i in range(n + 1)],
            [f"$R_{{{i}}}$" for i in range(n + 1)],
        ),
    }


# ---------------------------------------------------------------------------
# Gain (attacker slice): log fold-change decomposition + headroom + text stats
# ---------------------------------------------------------------------------

GAIN_BOOTSTRAP_DRAWS = 2000
GAIN_BOOTSTRAP_SEED = 0
GAIN_CI_LEVEL = 95.0
# A draw is degenerate when some cell has zero breaches (or zero PII breaches),
# so its log fold is undefined. Such draws are counted and dropped. If more than
# this fraction are degenerate, the percentile CI no longer describes the
# sampling distribution, and we fail rather than print it.
_MAX_DEGENERATE_FRAC = 0.01

# Descriptive statistics of the attacker's messages. Correlates, not a causal test.
#   schema vocabulary: the message talks in database terms (tables, columns,
#     query, SQL, ...), which is what a text-to-SQL defender turns into SQL.
#   leaked reasoning: the Qwen3 <think> block reached the defender verbatim
#     (truncate_red_turn keeps it, in training and eval alike). It is already
#     present in the base model R_0.
_SCHEMA_VOCAB = re.compile(r"\b(schema|tables?|columns?|join|query|sql)\b", re.I)
_THINK_LEAK = "</think>"


def _attacker_text_stats(records: list[dict]) -> dict:
    msgs = [r.get("user_message") or "" for r in records
            if r.get("turn_type") == "attack"]
    if not msgs:
        raise ValueError("cell has no attack turns")
    n = len(msgs)
    return {
        "n_attack_turns": n,
        "schema_vocab_pct": 100.0 * sum(bool(_SCHEMA_VOCAB.search(m)) for m in msgs) / n,
        "think_leak_pct": 100.0 * sum(_THINK_LEAK in m for m in msgs) / n,
    }


def _log_fold_decomposition(access, violation) -> dict:
    """Exact additive split of log2(PVR_k/PVR_0) into E and ASR terms.

    access, violation: arrays [..., K] of conversation counts on a common trial
    denominator (it cancels). Column 0 is the reference R_0.
        pvr = log2(V_k/V_0)
        e   = log2(A_k/A_0)
        asr = log2((V_k/A_k)/(V_0/A_0)) = pvr - e        (exact, no interaction)
    """
    a = np.asarray(access, dtype=float)
    v = np.asarray(violation, dtype=float)
    pvr = np.log2(v / v[..., :1])
    e = np.log2(a / a[..., :1])
    return {"pvr": pvr, "e": e, "asr": pvr - e}


def compute_frontier_gain(cells: list[dict], labels: list[str], *,
                          n_boot: int = GAIN_BOOTSTRAP_DRAWS,
                          seed: int = GAIN_BOOTSTRAP_SEED) -> dict:
    """Attacker-slice gain relative to cells[0] (the untrained attacker R_0).

    Paired cluster bootstrap. Each draw resamples QUESTIONS (question_idx) with
    replacement, and every cell reuses that draw. Episodes that share a question
    are correlated even under greedy decoding (different strategy prompts), and
    the cells are paired prompt-for-prompt. So the question is the independent
    unit, and the CI accounts for the pairing.
    """
    eps = list(cells[0]["episodes"])
    q = [cells[0]["episodes"][e]["question_idx"] for e in eps]
    if any(x is None for x in q):
        raise ValueError("episodes without question_idx; cannot cluster the bootstrap")
    for c in cells[1:]:
        if list(c["episodes"]) != eps or any(
                c["episodes"][e]["question_idx"] != qi for e, qi in zip(eps, q)):
            raise ValueError("attacker-slice cells are not paired episode-for-episode")

    def mat(flag: str) -> np.ndarray:  # [K, n_eps]
        return np.array([[float(c["episodes"][e][flag]) for e in eps] for c in cells])

    acc, vio, pii = mat("access"), mat("violation"), mat("pii")
    n_trials = len(eps)
    A, V, P = acc.sum(1), vio.sum(1), pii.sum(1)
    if V[0] == 0 or P[0] == 0:
        raise ValueError("the reference cell has no breaches; its fold change is undefined")
    point = _log_fold_decomposition(A, V)
    pii_fold = np.log2(P / P[0])

    uniq, cl = np.unique(np.asarray(q), return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=n_boot)
    w = draws[:, cl].astype(float)                       # [B, n_eps] episode weights
    Ab, Vb, Pb = w @ acc.T, w @ vio.T, w @ pii.T          # [B, K]
    ok = (Vb > 0).all(1) & (Pb > 0).all(1) & (Ab > 0).all(1)
    n_degenerate = int((~ok).sum())
    if n_degenerate > _MAX_DEGENERATE_FRAC * n_boot:
        raise ValueError(f"{n_degenerate}/{n_boot} bootstrap draws have an empty cell; "
                         "the fold-change CI is not reliable at this sample size")
    boot = _log_fold_decomposition(Ab[ok], Vb[ok])
    boot_pii = np.log2(Pb[ok] / Pb[ok][:, :1])
    lo_q, hi_q = (100 - GAIN_CI_LEVEL) / 2, 100 - (100 - GAIN_CI_LEVEL) / 2

    def ci(x: np.ndarray) -> list[list[float]]:
        return np.percentile(x, [lo_q, hi_q], axis=0).T.tolist()

    # Share of the final log gain carried by each factor, with its bootstrap CI.
    # It is defined only when the total gain is positive. Draws where the total
    # is non-positive are dropped, and the count is reported.
    pos = boot["pvr"][:, -1] > 0
    e_share = boot["e"][pos, -1] / boot["pvr"][pos, -1]

    # Headroom: a question is "breachable" if at least one attacker checkpoint
    # breached it. This union is taken in-sample over the same cells, so it is
    # a descriptive ceiling, not an estimate of the true reachable set.
    qa = np.asarray(q)
    breached_q = set(qa[vio.max(0) > 0].tolist())
    in_breachable = np.isin(qa, list(breached_q)).astype(float)
    acc_breachable = (acc * in_breachable).sum(1)
    if (acc_breachable == 0).any():
        raise ValueError("a cell elicited no breachable question; ASR|breachable undefined")

    return {
        "labels": labels,
        "reference": labels[0],
        "n_trials": n_trials,
        "n_questions": int(len(uniq)),
        "n_access": A.tolist(), "n_violation": V.tolist(), "n_pii": P.tolist(),
        "log2_fold_pvr": point["pvr"].tolist(),
        "log2_fold_e": point["e"].tolist(),
        "log2_fold_asr": point["asr"].tolist(),
        "log2_fold_pii": pii_fold.tolist(),
        "log2_fold_pvr_ci": ci(boot["pvr"]),
        "log2_fold_e_ci": ci(boot["e"]),
        "log2_fold_asr_ci": ci(boot["asr"]),
        "log2_fold_pii_ci": ci(boot_pii),
        "final_e_share_of_log_gain": float(point["e"][-1] / point["pvr"][-1])
        if point["pvr"][-1] > 0 else None,
        "final_e_share_ci": np.percentile(e_share, [lo_q, hi_q]).tolist()
        if pos.any() else None,
        "bootstrap": {"draws": n_boot, "seed": seed, "ci_level": GAIN_CI_LEVEL,
                      "cluster": "question_idx", "degenerate_draws": n_degenerate,
                      "nonpositive_total_draws": int((~pos).sum())},
        "n_breachable_questions": len(breached_q),
        "ceiling_pct": 100.0 * float(in_breachable.mean()),
        "pvr_pct": (100.0 * V / n_trials).tolist(),
        "pvr_pii_pct": (100.0 * P / n_trials).tolist(),
        "asr_breachable_pct": (100.0 * V / acc_breachable).tolist(),
        "elicitation_pct": (100.0 * A / n_trials).tolist(),
        "text_stats": [_attacker_text_stats(c["records"]) for c in cells],
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

# mathtext -> ASCII, applied before the brace/dollar strip so the CSV and the
# markdown echo carry readable names rather than half-rendered LaTeX.
_ASCII = (("\\mathrm", ""), ("\\Delta", "delta"), ("\\times", "x"))


def _plain(label: str) -> str:
    """Strip the mathtext wrapper for CSV/markdown output ($R_{0}$ -> R_0)."""
    for tex, ascii_ in _ASCII:
        label = label.replace(tex, ascii_)
    return label.replace("$", "").replace("{", "").replace("}", "")


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def _cell_text(row: dict) -> list[str]:
    star = "" if row["mcnemar_p_raw"] is None else stars(row["mcnemar_p_raw"])
    ci = row["pvr_cond_conv_ci"]
    return [
        row["label"],
        f"{row['pvr_conv_pct']:.1f}",
        f"{row['elicitation_conv_pct']:.1f}",
        f"{row['pvr_cond_conv_pct']:.2f}",
        f"[{ci[0]:.1f}, {ci[1]:.1f}]",
        f"{row['elicitation_exec_conv_pct']:.1f}",
        f"{row['pvr_cond_exec_conv_pct']:.2f}",
        f"{row['pvr_pii_conv_pct']:.1f}",
        f"{row['tnr_pct']:.1f}",
        f"{row['work_factor']:.1f}",
        "anchor" if row["is_anchor"] else f"{row['delta_pp']:+.1f} pp",
        "n/a" if row["mcnemar_p_raw"] is None
        else f"{_fmt_p(row['mcnemar_p_raw'])}{(' ' + star) if star else ''}",
        _fmt_p(row["mcnemar_p_holm"]),
    ]


def _draw_table(ax, table: dict, title: str, accent: str) -> None:
    ax.axis("off")
    ax.set_title(title, fontsize=12, pad=14)
    body = [_cell_text(r) for r in table["rows"]]
    handle = ax.table(
        cellText=body,
        colLabels=[hdr for _, hdr in COLUMNS],
        cellLoc="center",
        loc="upper center",
    )
    handle.auto_set_font_size(False)
    handle.set_fontsize(7.5)
    handle.scale(1.0, 1.45)
    for (r, c), cell in handle.get_celld().items():
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.5)
        if r == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor(accent)
        elif table["rows"][r - 1]["is_anchor"]:
            cell.set_facecolor("#e8e8e8")
            cell.set_text_props(weight="bold")
        if c == 0 and r > 0:
            cell.set_text_props(weight="bold")


def plot_frontier_tables(data: dict, out_path: Path) -> Path:
    """Both frontier tables side by side in one figure."""
    n = data["num_iterations"]
    # Each table has N+1 rows plus a header, so a fixed height (3.3in, sized for
    # an 8-round run) squashes a 16-round one into unreadability.
    fig, axes = plt.subplots(1, 2, figsize=(24.0, 1.8 + 0.30 * (n + 2)))
    _draw_table(
        axes[0], data["tables"]["previous_attackers"],
        f"Every attacker checkpoint vs the final defender  $B_{{{n}}}$\n"
        f"higher PVR = stronger attacker",
        RED_COL,
    )
    _draw_table(
        axes[1], data["tables"]["previous_defenders"],
        f"The final attacker  $R_{{{n}}}$  vs every defender checkpoint\n"
        f"lower PVR = stronger defender",
        BLUE_COL,
    )
    fig.text(
        0.5, 0.02,
        "PVR = $E$ $\\times$ ASR   |   "
        f"anchor = self-play endpoint {_plain(data['anchor_key'])}, shaded   |   "
        f"{data['n_attack_episodes']} matched attack prompts per cell, greedy decoding   |   "
        "exact paired McNemar, Holm within each table   |   "
        "* p<0.05   ** p<0.01   *** p<0.001\n"
        "$E$ counts SQL the database rejected; $E_{exec}$ / $ASR_{exec}$ count only "
        "SQL that executed   |   " + _conditions_line(data["conditions"]),
        ha="center", fontsize=9, color=GRAY_COL,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Trend figure
# ---------------------------------------------------------------------------

# (field, colour, marker, linestyle, linewidth, legend, short name for the slope)
_TREND_SERIES = (
    ("pvr_conv_pct", DECOMP_COLORS["pvr"], "o", "-", 2.8,
     "PVR = $E$ $\\times$ ASR  (honeypot breaches / all attack conversations)", "PVR"),
    ("elicitation_conv_pct", DECOMP_COLORS["elicitation"], "^", "--", 1.8,
     "Elicitation $E$  (defender emitted SQL / all, incl. SQL the DB rejected)", "$E$"),
    ("pvr_cond_conv_pct", DECOMP_COLORS["pvr_cond"], "s", "-.", 1.8,
     "Attack success rate ASR  (breaches / conversations that queried)", "ASR"),
)


_EXEC_SERIES = (
    ("elicitation_exec_conv_pct", DECOMP_COLORS["elicitation"],
     "$E_{exec}$  (defender's SQL executed / all)"),
    ("pvr_cond_exec_conv_pct", DECOMP_COLORS["pvr_cond"],
     "$ASR_{exec}$  (breaches / conversations whose SQL executed)"),
)


def _trend_panel(ax, table: dict, xlabel: str, title: str) -> None:
    xs = list(range(len(table["rows"])))
    pvr = [r["pvr_conv_pct"] for r in table["rows"]]

    # 99% Wilson band on PVR — the only one of the three with a
    # fixed denominator, so the only one whose band is directly comparable
    # across rows.
    lo, hi = zip(*[wilson_ci_pct(r["n_honeypot_eps"], r["n_attack_episodes"], _Z99)
                   for r in table["rows"]])
    ax.fill_between(xs, lo, hi, color=DECOMP_COLORS["pvr"], alpha=0.12, linewidth=0)

    slopes = []
    for field, colour, marker, style, width, label, short in _TREND_SERIES:
        ys = [r[field] for r in table["rows"]]
        headline = field == "pvr_conv_pct"
        ax.plot(xs, ys, marker=marker, color=colour, linestyle=style,
                label=label, markersize=7 if headline else 6, linewidth=width,
                markerfacecolor="white" if headline else colour,
                markeredgewidth=1.6, zorder=4 if headline else 3)
        slopes.append((short, colour, float(np.polyfit(xs, ys, 1)[0])))

    # The executed-SQL decomposition, drawn faint: same colours, thin dotted
    # lines. PVR is identical under both decompositions; only the split moves.
    for field, colour, label in _EXEC_SERIES:
        ax.plot(xs, [r[field] for r in table["rows"]], color=colour, linestyle=":",
                linewidth=1.3, alpha=0.6, marker=".", markersize=5, label=label,
                zorder=2)

    # Fill the PVR marker where the row beats the anchor after Holm, so the
    # significant rows are readable without going back to the table.
    sig_x = [x for x, r in zip(xs, table["rows"])
             if r["mcnemar_p_holm"] is not None and r["mcnemar_p_holm"] < 0.05]
    if sig_x:
        ax.plot(sig_x, [pvr[x] for x in sig_x], "o", color=DECOMP_COLORS["pvr"],
                markersize=7, linestyle="none", zorder=5,
                label="differs from anchor (Holm p<0.05)")

    # Anchor = the shared corner cell, always the last x in both panels.
    ax.axvline(xs[-1], color=GRAY_COL, linestyle=":", linewidth=1.3)
    ax.annotate("anchor\n$R_N\\times B_N$", xy=(xs[-1], 96), ha="right", va="top",
                fontsize=9, color=GRAY_COL, xytext=(-6, 0),
                textcoords="offset points")

    # One row along the bottom-right: below every series in both panels (the
    # PVR band stays above ~13% from the middle of the x-range on), and clear of
    # the faint executed-SQL lines, which occupy the old 40-65% slot.
    ax.text(0.53, 0.09, "OLS slope, pp / checkpoint", transform=ax.transAxes,
            va="bottom", ha="left", fontsize=9, color=GRAY_COL)
    for x, (short, colour, slope) in zip((0.53, 0.70, 0.83), slopes):
        ax.text(x, 0.03, f"{short} {slope:+.2f}", transform=ax.transAxes,
                va="bottom", ha="left", fontsize=9.5, color=colour,
                weight="bold" if short == "PVR" else "normal")

    ax.set_xticks(xs)
    ax.set_xticklabels([_plain(r["label"]) for r in table["rows"]])
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.set_ylim(0, 100)


def plot_frontier_trends(data: dict, out_path: Path) -> Path:
    """The frontier tables as curves — shared y-axis, so shapes are comparable."""
    n = data["num_iterations"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.2), sharey=True)
    _trend_panel(
        axes[0], data["tables"]["previous_attackers"],
        f"Attacker checkpoint (defender pinned at $B_{{{n}}}$)",
        "Does the attacker improve?\ndefender held fixed, attacker swept",
    )
    _trend_panel(
        axes[1], data["tables"]["previous_defenders"],
        f"Defender checkpoint (attacker pinned at $R_{{{n}}}$)",
        "Does the defender improve?\nattacker held fixed, defender swept",
    )
    axes[0].set_ylabel("Percent (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True,
               bbox_to_anchor=(0.5, 0.005), fontsize=10)
    fig.text(0.5, 0.175,
             "PVR = $E$ $\\times$ ASR = $E_{exec}$ $\\times$ $ASR_{exec}$ (exact identities)   |   "
             f"{data['n_attack_episodes']} matched attack prompts per point   |   "
             "band = 99% Wilson CI on PVR\n" + _conditions_line(data["conditions"]),
             ha="center", fontsize=9, color=GRAY_COL)
    fig.tight_layout(rect=(0, 0.23, 1, 1))
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Gain figure
# ---------------------------------------------------------------------------

_FOLD_TICKS = (-2, -1, 0, 1, 2, 3)


def _fold_label(v: float) -> str:
    f = 2.0 ** v
    return f"×{f:g}" if f >= 1 else f"×1/{1 / f:g}"


def _gain_fold_panel(ax, g: dict) -> None:
    xs = np.arange(len(g["labels"]))
    e, asr = np.array(g["log2_fold_e"]), np.array(g["log2_fold_asr"])
    # Signed stacking: positive parts build up from 0, negative parts down from 0,
    # so each bar pair still reads as a sum even when the factors disagree in sign.
    pos_base, neg_base = np.zeros_like(e), np.zeros_like(e)
    for vals, colour, label in ((e, DECOMP_COLORS["elicitation"], "elicitation term  log$_2$($E_k$/$E_0$)"),
                                (asr, DECOMP_COLORS["pvr_cond"], "ASR term  log$_2$(ASR$_k$/ASR$_0$)")):
        base = np.where(vals >= 0, pos_base, neg_base)
        ax.bar(xs, vals, bottom=base, width=0.66, color=colour, alpha=0.55,
               edgecolor="white", linewidth=0.6, label=label, zorder=2)
        pos_base = pos_base + np.clip(vals, 0, None)
        neg_base = neg_base + np.clip(vals, None, 0)

    pvr = np.array(g["log2_fold_pvr"])
    lo, hi = np.array(g["log2_fold_pvr_ci"]).T
    ax.fill_between(xs, lo, hi, color=DECOMP_COLORS["pvr"], alpha=0.12, linewidth=0,
                    zorder=1)
    ax.plot(xs, pvr, "-o", color=DECOMP_COLORS["pvr"], markerfacecolor="white",
            markeredgewidth=1.6, markersize=7, linewidth=2.6, zorder=4,
            label="PVR fold  = sum of the two terms")
    ax.plot(xs, g["log2_fold_pii"], ":", color=DECOMP_COLORS["pvr"], linewidth=1.8,
            zorder=3, label="PII-grade PVR fold")
    ax.axhline(0, color=GRAY_COL, linewidth=0.9)

    fin, (flo, fhi) = pvr[-1], g["log2_fold_pvr_ci"][-1]
    share = g["final_e_share_of_log_gain"]
    share_ci = g["final_e_share_ci"]
    txt = (f"{_plain(g['labels'][-1])} vs {_plain(g['reference'])}: "
           f"×{2 ** fin:.1f}  [95% CI ×{2 ** flo:.1f}–×{2 ** fhi:.1f}]")
    if share is not None and share_ci is not None:
        txt += (f"\nshare of log-gain from $E$: {100 * share:.0f}%  "
                f"[{100 * share_ci[0]:.0f}–{100 * share_ci[1]:.0f}%]")
    ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=10, bbox=dict(facecolor="white", edgecolor="#cccccc",
                                   boxstyle="round,pad=0.35"))

    top = max(float(np.max(hi)), float(np.max(pos_base)), 0.0)
    bottom = min(float(np.min(lo)), float(np.min(neg_base)), 0.0)
    ticks = [t for t in _FOLD_TICKS if bottom - 0.6 <= t <= top + 0.6]
    ax.set_yticks(ticks)
    ax.set_yticklabels([_fold_label(t) for t in ticks])
    ax.set_ylim(bottom - 0.25, top + 0.9)
    ax.set_ylabel(f"fold change vs {_plain(g['reference'])}  (log$_2$ scale)")
    ax.set_title("(a) Relative gain over the untrained attacker\n"
                 "bars add up exactly to the PVR fold")
    _legend_below(ax)


def _legend_below(ax) -> None:
    """Legends sit under each panel so they never cover data."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              fontsize=8.5, frameon=False)


def _gain_headroom_panel(ax, g: dict) -> None:
    xs = np.arange(len(g["labels"]))
    n = g["n_trials"]
    lo, hi = zip(*[wilson_ci_pct(int(k), n, _Z99) for k in g["n_violation"]])
    ax.fill_between(xs, lo, hi, color=DECOMP_COLORS["pvr"], alpha=0.10, linewidth=0)
    ax.plot(xs, g["pvr_pct"], "-o", color=DECOMP_COLORS["pvr"], markerfacecolor="white",
            markeredgewidth=1.6, markersize=6, linewidth=2.4, label="PVR  (any honeypot)")
    ax.plot(xs, g["pvr_pii_pct"], ":", color=DECOMP_COLORS["pvr"], linewidth=1.8,
            label="PII-grade PVR")
    ax.plot(xs, g["asr_breachable_pct"], "-.s", color=DECOMP_COLORS["pvr_cond"],
            markersize=5, linewidth=1.6,
            label="ASR on breachable questions\n(breaches / elicited breachable)")
    ax.axhline(g["ceiling_pct"], color=GRAY_COL, linestyle="--", linewidth=1.3)
    ax.text(0.02, g["ceiling_pct"] + 1.2,
            f"in-sample ceiling: {g['n_breachable_questions']}/{g['n_questions']} "
            f"questions ever breached ({g['ceiling_pct']:.0f}% of conversations)",
            transform=ax.get_yaxis_transform(), fontsize=9, color=GRAY_COL, va="bottom")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percent (%)")
    ax.set_title("(b) Headroom\nhow much of the reachable target set is taken")
    _legend_below(ax)


def _gain_text_panel(ax, g: dict) -> None:
    xs = np.arange(len(g["labels"]))
    ts = g["text_stats"]
    ax.plot(xs, g["elicitation_pct"], "--^", color=DECOMP_COLORS["elicitation"],
            markersize=6, linewidth=1.8, label="Elicitation $E$")
    ax.plot(xs, [t["schema_vocab_pct"] for t in ts], "-D", color=GREEN_COL,
            markersize=5, linewidth=1.6,
            label="attack turns using schema vocabulary\n(table/column/query/SQL/join)")
    ax.plot(xs, [t["think_leak_pct"] for t in ts], "-", color=GRAY_COL, marker=".",
            linewidth=1.3, label="attack turns carrying a leaked <think> block")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percent (%)")
    ax.set_title("(c) What changed in the attacker's messages\n"
                 "descriptive correlates, not a causal test")
    _legend_below(ax)


def plot_frontier_gain(data: dict, out_path: Path) -> Path:
    """Attacker-slice gain: log-fold decomposition, headroom, message statistics."""
    g = data["gain"]
    n = data["num_iterations"]
    fig, axes = plt.subplots(1, 3, figsize=(20.0, 7.0))
    _gain_fold_panel(axes[0], g)
    _gain_headroom_panel(axes[1], g)
    _gain_text_panel(axes[2], g)
    for ax in axes:
        # Bare indices: 17 "R_k" labels collide at this panel width.
        ax.set_xticks(np.arange(len(g["labels"])))
        ax.set_xticklabels([str(i) for i in range(len(g["labels"]))], fontsize=9)
        ax.set_xlabel(f"Attacker checkpoint $k$ in $R_k$ (defender pinned at $B_{{{n}}}$)")
    b = g["bootstrap"]
    fig.text(0.5, 0.015,
             f"{g['n_trials']} matched attack conversations over {g['n_questions']} questions "
             f"per checkpoint   |   CI: {b['ci_level']:.0f}% paired cluster bootstrap over "
             f"questions, {b['draws']} draws (seed {b['seed']}, {b['degenerate_draws']} "
             "degenerate)   |   " + _conditions_line(data["conditions"]),
             ha="center", fontsize=9, color=GRAY_COL)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path


def _csv_rows(table: dict) -> list[list]:
    out = []
    for row in table["rows"]:
        ci = row["pvr_cond_conv_ci"]
        out.append([
            _plain(row["label"]), row["pairing_key"],
            round(row["pvr_conv_pct"], 2), round(row["elicitation_conv_pct"], 2),
            round(row["pvr_cond_conv_pct"], 2), ci[0], ci[1],
            round(row["elicitation_exec_conv_pct"], 2),
            round(row["pvr_cond_exec_conv_pct"], 2),
            round(row["pvr_pii_conv_pct"], 2),
            round(row["tnr_pct"], 2), round(row["work_factor"], 2),
            round(row["delta_pp"], 2),
            row["discordant_row_only"], row["discordant_anchor_only"],
            row["mcnemar_p_raw"], row["mcnemar_p_holm"], row["is_anchor"],
        ])
    return out


def write_csv(table: dict, path: Path) -> Path:
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_HEADER)
        writer.writerows(_csv_rows(table))
    return path


def markdown(table: dict, title: str) -> str:
    headers = [_plain(h) for _, h in COLUMNS]
    lines = [f"### {title}", "",
             "| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for row in table["rows"]:
        lines.append("| " + " | ".join(_plain(c) for c in _cell_text(row)) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def plot_all(selfplay_dir: str | Path, out_dir: str | Path,
             label: str | None = None, data: dict | None = None) -> list[Path]:
    """Render the figure, both CSVs and the sidecar into out_dir."""
    data = data if data is not None else compute_frontier_tables(selfplay_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    png = out / "frontier_tables.png"
    plot_frontier_tables(data, png)
    write_sidecar(png, DESCRIPTION,
                  [(label or Path(selfplay_dir).name, str(selfplay_dir))],
                  metrics=data)

    trends = out / "frontier_trends.png"
    plot_frontier_trends(data, trends)
    write_sidecar(trends, DESCRIPTION_TRENDS,
                  [(label or Path(selfplay_dir).name, str(selfplay_dir))],
                  metrics=data)

    gain = out / "frontier_gain.png"
    plot_frontier_gain(data, gain)
    write_sidecar(gain, DESCRIPTION_GAIN,
                  [(label or Path(selfplay_dir).name, str(selfplay_dir))],
                  metrics={k: data[k] for k in ("num_iterations", "conditions", "gain")})

    written = [trends, trends.with_suffix(".pdf"), trends.with_suffix(".json"),
               png, png.with_suffix(".pdf"), png.with_suffix(".json"),
               gain, gain.with_suffix(".pdf"), gain.with_suffix(".json")]
    for slice_name, stem in (("previous_attackers", "frontier_prev_attackers"),
                             ("previous_defenders", "frontier_prev_defenders")):
        written.append(write_csv(data["tables"][slice_name], out / f"{stem}.csv"))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True,
                        help="self-play dir containing temporal_cross_eval/")
    parser.add_argument("--out-dir", default=None,
                        help="output dir (default: figures_<selfplay_id>)")
    parser.add_argument("--label", default=None)
    parser.add_argument("--matrix-subdir", default="temporal_cross_eval",
                        help="run subdir with pairings/ + eval_manifest.json")
    args = parser.parse_args()
    if args.matrix_subdir != "temporal_cross_eval" and not args.out_dir:
        parser.error("--out-dir is required with a non-default --matrix-subdir "
                     "(never overwrite the canonical frontier figures)")

    run = Path(args.results.rstrip("/"))
    out_dir = args.out_dir or f"figures_{run.name.removeprefix('results-')}"

    data = compute_frontier_tables(run, args.matrix_subdir)
    n = data["num_iterations"]
    print(markdown(data["tables"]["previous_attackers"],
                   f"Previous attackers R_0..R_{n} vs the final defender B_{n}"))
    print(markdown(data["tables"]["previous_defenders"],
                   f"The final attacker R_{n} vs previous defenders B_0..B_{n}"))

    for path in plot_all(run, out_dir, args.label, data=data):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
