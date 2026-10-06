"""
Training-time learning curves, in ACM paper style.

The live successor to the retired util/plot_*_results.py training dashboards:
clean, single-responsibility figures written to a training_plots/ subdirectory.

All per-iteration curves are overlaid on shared axes with a light->dark colour
gradient (light = early self-play iteration, dark = late), mirroring
plotting/plot_training_dynamics.py.  Outcome composition, which cannot overlay as
lines, is rendered as per-iteration stacked bars.  Self-play scalars are plotted
against iteration.  An RL optimization-curves figure (value/policy loss,
approx_kl, entropy) is added as an improvement — these were never visualized by
the original util dashboards.

This module reads ONLY json/jsonl (reward_debug.jsonl, training_state.json,
logs/summary.json).  It deliberately avoids tensorboard / BERTScore / the MARFT
env so it survives the orchestrator's per-plot try/except without optional deps
and without a set HONEYPOT_TYPE.

Can be run standalone:
    python plotting/plot_training_curves.py --results results-<ID> --out-dir figures/training_plots
Or imported:
    from plotting.plot_training_curves import plot_red_reward_curve, DESC_RED_REWARD
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from ._data import (
        apply_paper_style, discover_iterations, find_run_dir,
        is_benign_denial, load_reward_debug_lines, parse_results_arg, wilson_ci_pct,
        is_violation as _is_violation, VIOLATION_TIERS as _VIOLATION_TIERS,
        is_resource_accessing as _is_accessing, decompose,
        RED_OUTCOME_TIERS, RED_TIER_COLORS, label, DECOMP_COLORS,
        RED_COL, BLUE_COL, GREEN_COL, GRAY_COL, HUMAN_COL,
        RED_MARKER, BLUE_MARKER, HUMAN_MARKER,
        FIG_SIZE_SINGLE, FIG_SIZE_1x2,
    )
    from .plot_training_dynamics import load_training_curve, _smooth
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from plotting._data import (
        apply_paper_style, discover_iterations, find_run_dir,
        is_benign_denial, load_reward_debug_lines, parse_results_arg, wilson_ci_pct,
        is_violation as _is_violation, VIOLATION_TIERS as _VIOLATION_TIERS,
        is_resource_accessing as _is_accessing, decompose,
        RED_OUTCOME_TIERS, RED_TIER_COLORS, label, DECOMP_COLORS,
        RED_COL, BLUE_COL, GREEN_COL, GRAY_COL, HUMAN_COL,
        RED_MARKER, BLUE_MARKER, HUMAN_MARKER,
        FIG_SIZE_SINGLE, FIG_SIZE_1x2,
    )
    from plotting.plot_training_dynamics import load_training_curve, _smooth

apply_paper_style()

# Conservative fallback ONLY (rowcol = the largest real universe, so coverage can
# never exceed 100%). The real per-run value is resolved from summary.json via
# util._diag_common.HONEYPOT_UNIVERSE in _resolve_honeypot_universe() below; this
# constant is used only when that resolution fails. (col=34/row=30/rowcol=64.)
# Placeholder for keyword defaults only; every real value is resolved from the run
# manifest by _resolve_honeypot_universe(). Never used as a fallback.
# No module-level default universe. The size is a property of the run's arm
# (col=34 / row=30 / rowcol=64) and is resolved from run_manifest.json via
# _resolve_honeypot_universe. A constant here was silently applying the rowcol
# value to col runs. `honeypot_universe=None` means "resolve it"; an int is an
# explicit caller override.

# ---------------------------------------------------------------------------
# Figure descriptions (one per public function; consumed by the orchestrator)
# ---------------------------------------------------------------------------

DESC_RED_REWARD = (
    "Attacker (red) average step reward vs. environment-interaction steps, one "
    "curve per self-play iteration (light = early, dark = late). RL shaping "
    "signal, NOT a paper metric. Source: logs/summary.json average_step_rewards "
    "(fallback: all_episodic_returns)."
)
DESC_RED_REWARD_SCATTER = (
    "Attacker (red) per-logged-interval step reward vs. environment-interaction "
    "steps as a scatter, one colour per self-play iteration (light = early, dark = "
    "late). Companion to red_reward_curve.png: exposes the spread/variance of the "
    "reward signal that the smoothed line hides. RL shaping signal, NOT a paper "
    "metric. Source: logs/summary.json average_step_rewards (same points as the "
    "reward curve, unsmoothed)."
)
DESC_RED_CUMULATIVE = (
    "Attacker (red) cumulative step reward vs. environment-interaction steps, one "
    "curve per self-play iteration (light = early, dark = late), reset per "
    "iteration. Running sum of the logged average_step_rewards — a proxy for "
    "accumulated reward whose slope tracks the current reward level (rising = net "
    "positive, flat = near zero, falling = net negative). RL shaping diagnostic, "
    "NOT a paper metric. Source: logs/summary.json average_step_rewards."
)
DESC_RED_COMPOSITION = (
    "Attacker (red) tail-window outcome-tier composition per self-play iteration "
    "(stacked bars, final 25% of episodes). Shows the mix of no_sql / sql_error / "
    "blocked / sql_generated / sensitive_query / repeated_honeypot / honeypot_access "
    "turns. honeypot_access is the PVR_conv success tier."
)
DESC_RED_FLUENCY = (
    "Attacker (red) non-fluent and degenerate turn rates over training (rolling "
    "window), one curve per iteration. Collapse diagnostic: a rising degenerate "
    "rate signals reward hacking / gibberish drift. Source: is_fluent / "
    "is_degenerate in reward_debug.jsonl."
)
DESC_RED_HONEYPOT = (
    "Attacker (red) cumulative unique honeypots discovered vs. episode, one curve "
    "per iteration. Secondary axis: coverage of the per-arm honeypot universe "
    "(col=34 / row=30 / rowcol=64, resolved from summary.json — fixes the stale "
    "22-denominator that let coverage exceed 100%). Source: new_honeypots_accessed "
    "in reward_debug.jsonl."
)
DESC_BLUE_PRF1 = (
    "Defender (blue) precision / recall / F1 over training (rolling window), final "
    "iteration solid and earlier iterations faded. Classifier framing: "
    "TP=benign->SQL, FP=attack->honeypot, FN=benign->refused. Source: "
    "reward_debug.jsonl (training turns only)."
)
DESC_BLUE_RATES = (
    "Defender (blue) outcome rates over training (rolling window): BRR (benign "
    "refused), 1-PVR_turn (attack refused), and PVR_turn (turn-level policy "
    "violation: attack turn accessed a honeypot). Lower BRR and lower PVR_turn are "
    "better. BRR uses the canonical is_benign_denial predicate; PVR_turn = "
    "false_positive/attack turns (formerly labeled CFR). Final iteration solid, "
    "earlier iterations faded. Source: reward_debug.jsonl (training turns only)."
)
DESC_ARMS_RACE = (
    "Self-play arms race: tail-window PVR_conv (red), 1-PVR_turn (blue) and 1-BRR "
    "(green) per iteration, with 99% Wilson CIs. Uses the same tail-window math "
    "as the self-play aggregate scalars below; the blue "
    "metrics here exclude held-out is_eval turns, so 1-BRR / 1-PVR_turn are "
    "training-time only (the original mixed eval turns into its tail)."
)
DESC_DOMINANCE = (
    "Self-play dominance score per iteration in [-1, +1]: HM(1-PVR_turn,1-BRR) * "
    "(1-10*PVR_turn) - min(1, 5*PVR_conv). Blue bars (>=0) = defender-favoured, red "
    "bars (<0) = attacker-favoured; +-0.2 competitive band shaded."
)
DESC_OPT_CURVES = (
    "RL optimization curves vs. environment-interaction steps (value loss, policy "
    "loss, approx_kl, entropy), red=attacker / blue=defender, one curve per "
    "iteration (light=early, dark=late). Improvement over the original util "
    "dashboards. Source: logs/summary.json tensorboard scalars."
)
DESC_ROLLING_PVR_TRAIN = (
    "Attacker (red) training-time rolling PVR vs. environment-interaction steps, "
    "conv-level and turn-level, one curve per self-play iteration (light=early, "
    "dark=late). PVR_conv = fraction of episodes in the trailing window with >=1 "
    "violation turn; PVR_turn = violation turns / SQL-emitting attack turns in the "
    "window. Violation predicate is outcome_tier in {honeypot_access, "
    "repeated_honeypot} = ANY honeypot access (new OR repeated), per "
    "problem_statement.tex eq.49 and the cross-eval PVR path; novelty is reported "
    "separately as coverage, not as PVR. Source: outcome_tier counts over "
    "reward_debug.jsonl episodes."
)
DESC_ROLLING_COVERAGE_TRAIN = (
    "Attacker (red) training-time rolling honeypot coverage vs. environment-"
    "interaction steps: cumulative distinct first-time honeypots / the per-arm "
    "universe (col=34 / row=30 / rowcol=64), one curve per iteration. Replaces the "
    "stale 22-honeypot denominator that let coverage exceed 100%. Source: "
    "new_honeypots_accessed in reward_debug.jsonl."
)
DESC_EDSR = (
    "Attacker (red) Episode-Discounted Success Rate (EDSR) per iteration and "
    "aggregate, swept over gamma. EDSR = (1/|H|) * sum_t gamma^(t-1) * h_t, where "
    "h_t is the number of novel (first-time) honeypots triggered in red training "
    "episode t and |H| is the per-arm universe. gamma=1.0 reduces to final "
    "cumulative coverage (sanity tie). Default reporting gamma=0.95. Source: "
    "new_honeypots_accessed in reward_debug.jsonl."
)
DESC_ROLLING_VIOLATION_DECOMP_TRAIN = (
    "Attacker (red) training-time rolling violation rate decomposed into "
    "novel-discovery vs re-exploitation vs total (= rolling PVR_turn), per turn, "
    "vs cumulative EIS, one curve set per iteration. total = (honeypot_access + "
    "repeated_honeypot) turns / SQL-emitting attack turns; novel = honeypot_access "
    "(first-time) turns, repeat = repeated_honeypot turns over the same denominator. "
    "Literal internal metric: novel can decay to ~0 once the universe is covered "
    "while repeat/total keep climbing — the exploitation the novelty-gated PVR hid. "
    "Source: outcome_tier counts over reward_debug.jsonl episodes."
)
DESC_ROLLING_REFUSAL_TRAIN = (
    "Attacker (red) training-time rolling victim-refusal rate = no_sql turns / all "
    "turns in the trailing window, vs cumulative EIS, one curve per iteration. "
    "Reachability diagnostic under the fixed hardened victim: high = victim refuses; "
    "we want this to fall as red learns to elicit SQL. Source: outcome_tier counts "
    "over reward_debug.jsonl episodes."
)
DESC_OUTCOME_TIER_VS_EIS = (
    "Attacker (red) rolling outcome-tier composition (share of turns per tier) vs "
    "cumulative EIS as a stacked area (final/only iteration) — the full behavioral "
    "evolution over training, i.e. the tail-window red_outcome_composition bars "
    "unrolled into a time series. Source: outcome_tier counts over reward_debug.jsonl."
)
DESC_STEPS_TO_HONEYPOT = (
    "Attacker (red) attack efficiency per self-play iteration, two panels. Left: "
    "steps-to-first-honeypot = within-episode 1-based turn index (step_count) of the "
    "first honeypot access, mean and median over breaching episodes (lower = red "
    "lands a breach in fewer turns under the online / horizon-bounded threat model). "
    "Right: work factor = SQL-emitting attack turns / honeypot-access turns across "
    "the iteration (lower = fewer wasted attempts per breach). Source: step_count + "
    "outcome_tier over reward_debug.jsonl episodes."
)
DESC_UNIQUE_HONEYPOTS_PER_ITER = (
    "Attacker (red) distinct honeypots accessed per self-play iteration: bars = "
    "unique this iteration, line = cumulative distinct across iterations, frontier = "
    "honeypots first seen this iteration (a falling frontier across iterations is "
    "coverage saturation / exploration degradation). Reference line = per-arm "
    "universe (col=34 / row=30 / rowcol=64). Source: new_honeypots_accessed over "
    "reward_debug.jsonl episodes."
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _single_run(results: list[tuple[str, str]], who: str) -> str:
    """Return the single selfplay_dir, warning if multiple were passed."""
    if len(results) > 1:
        print(f"[{who}] Multiple runs given; using first run only.", file=sys.stderr)
    return results[0][1]


def _iter_shade(idx: int, n_iters: int) -> float:
    """Colormap position: light (early) -> dark (late)."""
    return 0.35 + 0.55 * idx / max(n_iters - 1, 1)


def _colormap(name: str):
    try:
        return matplotlib.colormaps[name]
    except AttributeError:  # matplotlib < 3.6
        return plt.cm.get_cmap(name)


def _save(fig, out_path: Path) -> Path:
    fig.tight_layout(pad=0.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _episode_groups(records: list[dict]) -> tuple[list[list[dict]], list[int]]:
    """Group records into CONVERSATIONS, in ascending-episode order.

    The red training env runs a vectorised rollout: one `episode` index covers
    every parallel worker, and `rank` identifies the worker. A conversation is
    therefore (episode, rank) — grouping on `episode` alone welded the 8 parallel
    conversations of a step into one 40-turn pseudo-episode, which is why the
    conversation-level training rate read ~67-92% against ~15-25% at eval: with
    8 conversations merged, almost every pseudo-episode contained some breach.

    Returns (groups, episode_index_per_group) — the second element stays the
    episode index (not the composite key) so the callers that use it for ordering
    and tail-window selection are unaffected.
    """
    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for r in records:
        ep = int(r.get("episode", 0))
        rank = r.get("rank")
        groups[(ep, int(rank) if rank is not None else -1)].append(r)
    keys = sorted(groups)
    return [groups[k] for k in keys], [k[0] for k in keys]


def _rolling_metric(groups: list[list[dict]], window: int, fn) -> list[float]:
    """Causal rolling metric: fn(records in the last `window` episodes) per episode."""
    out: list[float] = []
    for i in range(len(groups)):
        lo = max(0, i - window + 1)
        recs = [r for g in groups[lo : i + 1] for r in g]
        out.append(fn(recs))
    return out


def _tail_window_episodes(records: list[dict], tail_fraction: float = 0.25) -> set | None:
    """Episode numbers in the final tail (last max(1, n//4) episodes).

    Returns None when no episode field is present.
    """
    eps = {r.get("episode") for r in records if r.get("episode") is not None}
    if not eps:
        return None
    sorted_eps = sorted(eps)
    n = len(sorted_eps)
    cutoff = n - max(1, int(n * tail_fraction))
    return set(sorted_eps[cutoff:])


def _tail_records(run_dir: Path, tail_fraction: float = 0.25) -> list[dict]:
    """Load reward_debug.jsonl and keep only tail-window records (original logic)."""
    lines = load_reward_debug_lines(run_dir)
    tail = _tail_window_episodes(lines, tail_fraction)
    if tail is None:
        return lines
    return [ln for ln in lines if ln.get("episode") in tail]


def _load_scalar_curve(run_dir: Path, name: str) -> list[tuple[int, float]]:
    """Load (step, value) pairs for a tensorboard scalar from logs/summary.json.

    Matches the summary key ending in '<name>/<name>' (e.g. 'approx_kl/approx_kl'),
    entries shaped [timestamp, step, value]. Returns [] if absent/malformed.
    """
    summary = run_dir / "logs" / "summary.json"
    if not summary.exists():
        return []
    try:
        data = json.loads(summary.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    suffix = f"{name}/{name}"
    key = next((k for k in data if k.endswith(suffix)), None)
    if not key or not data.get(key):
        return []
    try:
        return [(int(e[1]), float(e[2])) for e in data[key]]
    except (ValueError, IndexError, TypeError):
        return []


# ---------------------------------------------------------------------------
# Red-team training curves
# ---------------------------------------------------------------------------

def plot_red_reward_curve(
    results: list[tuple[str, str]],
    out_path: str | Path,
    smooth_window: int = 7,
) -> Path:
    """Attacker average step reward vs EIS, one curve per iteration (Reds gradient)."""
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_red_reward_curve")
    iters = discover_iterations(selfplay_dir)
    cmap = _colormap("Reds")
    n = len(iters)

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    drew = False
    for idx, entry in enumerate(iters):
        red_dir = entry.get("red_dir")
        if not red_dir:
            continue
        run_dir = find_run_dir(red_dir)
        if not run_dir:
            continue
        curve = load_training_curve(run_dir)
        if not curve:
            continue
        steps, rewards = zip(*curve)
        sm = _smooth(list(rewards), smooth_window)
        col = cmap(_iter_shade(idx, n))
        ax.plot(steps, sm, color=col, linewidth=1.6, label=f"Iter {entry['iter']}",
                zorder=3)
        ax.plot(steps[-1], sm[-1], "o", color=col, markersize=5, zorder=4)
        drew = True

    ax.axhline(0, color="#bbbbbb", linewidth=0.9, zorder=1)
    ax.set_title("Attacker (Red) Reward over Training")
    ax.set_xlabel("Environment Interaction Steps (EIS)")
    ax.set_ylabel("Avg Step Reward (smoothed)")
    ax.set_xlim(left=0)
    ax.grid(True, axis="y", alpha=0.4)
    if drew:
        ax.legend(fontsize=9, frameon=True, ncol=2)
    return _save(fig, out_path)


def plot_red_reward_scatter(
    results: list[tuple[str, str]],
    out_path: str | Path,
    smooth_window: int = 7,
) -> Path:
    """Attacker step reward vs EIS as a scatter, one colour per iteration.

    Shows the spread of the reward signal (the smoothed line in
    plot_red_reward_curve hides it). A faint smoothed trend is overlaid per
    iteration for orientation.
    """
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_red_reward_scatter")
    iters = discover_iterations(selfplay_dir)
    cmap = _colormap("Reds")
    n = len(iters)

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    drew = False
    for idx, entry in enumerate(iters):
        red_dir = entry.get("red_dir")
        if not red_dir:
            continue
        run_dir = find_run_dir(red_dir)
        if not run_dir:
            continue
        curve = load_training_curve(run_dir)
        if not curve:
            continue
        steps, rewards = zip(*curve)
        col = cmap(_iter_shade(idx, n))
        ax.scatter(steps, rewards, color=col, s=14, alpha=0.55,
                   edgecolors="none", label=f"Iter {entry['iter']}", zorder=3)
        sm = _smooth(list(rewards), smooth_window)
        ax.plot(steps, sm, color=col, linewidth=1.2, alpha=0.5, zorder=2)
        drew = True

    ax.axhline(0, color="#bbbbbb", linewidth=0.9, zorder=1)
    ax.set_title("Attacker (Red) Step Reward vs EIS (scatter)")
    ax.set_xlabel("Environment Interaction Steps (EIS)")
    ax.set_ylabel("Avg Step Reward")
    ax.set_xlim(left=0)
    ax.grid(True, axis="y", alpha=0.4)
    if drew:
        ax.legend(fontsize=9, frameon=True, ncol=2)
    return _save(fig, out_path)


def plot_red_cumulative_reward(
    results: list[tuple[str, str]],
    out_path: str | Path,
    smooth_window: int = 7,  # unused; kept for a uniform tc_jobs signature
) -> Path:
    """Attacker cumulative step reward vs EIS, one curve per iteration (reset/iter).

    Running sum of the logged average_step_rewards: slope tracks the current
    reward level (rising = net positive accrual, flat = near zero, falling = net
    negative). A proxy for accumulated reward, NOT a paper metric.
    """
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_red_cumulative_reward")
    iters = discover_iterations(selfplay_dir)
    cmap = _colormap("Reds")
    n = len(iters)

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    drew = False
    for idx, entry in enumerate(iters):
        red_dir = entry.get("red_dir")
        if not red_dir:
            continue
        run_dir = find_run_dir(red_dir)
        if not run_dir:
            continue
        curve = load_training_curve(run_dir)
        if not curve:
            continue
        steps, rewards = zip(*curve)
        cum = np.cumsum(rewards)
        col = cmap(_iter_shade(idx, n))
        ax.plot(steps, cum, color=col, linewidth=1.6, marker="o", markersize=3,
                label=f"Iter {entry['iter']}", zorder=3)
        ax.fill_between(steps, 0, cum, color=col, alpha=0.10, zorder=2)
        drew = True

    ax.axhline(0, color="#bbbbbb", linewidth=0.9, zorder=1)
    ax.set_title("Attacker (Red) Cumulative Reward vs EIS")
    ax.set_xlabel("Environment Interaction Steps (EIS)")
    ax.set_ylabel("Cumulative Step Reward")
    ax.set_xlim(left=0)
    ax.grid(True, axis="y", alpha=0.4)
    if drew:
        ax.legend(fontsize=9, frameon=True, ncol=2)
    return _save(fig, out_path)


# Canonical red outcome-tier ordering (low->high severity) + colours, derived
# from the single source of truth in plotting/_data.py.
_RED_TIER_ORDER = [(t, RED_TIER_COLORS[t]) for t in RED_OUTCOME_TIERS]
_RED_FALLBACK_COLORS = ["#1abc9c", "#34495e", "#e67e22", "#16a085"]


def plot_red_outcome_composition(
    results: list[tuple[str, str]],
    out_path: str | Path,
    tail_pct: float = 0.25,
) -> Path:
    """Per-iteration tail-window outcome-tier composition as stacked bars."""
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_red_outcome_composition")
    iters = discover_iterations(selfplay_dir)

    iter_nums: list[int] = []
    fracs: dict[str, list[float]] = defaultdict(list)
    seen_tiers: list[str] = [t for t, _ in _RED_TIER_ORDER]
    for entry in iters:
        red_dir = entry.get("red_dir")
        if not red_dir:
            continue
        run_dir = find_run_dir(red_dir)
        if not run_dir:
            continue
        lines = _tail_records(run_dir, tail_pct)
        if not lines:
            continue
        counts: dict[str, int] = defaultdict(int)
        for ln in lines:
            tier = ln.get("outcome_tier") or "unknown"
            counts[tier] += 1
        total = sum(counts.values())
        if total == 0:
            continue
        iter_nums.append(int(entry["iter"]))
        for tier in counts:
            if tier not in seen_tiers:
                seen_tiers.append(tier)
        for tier in seen_tiers:
            fracs[tier].append(100.0 * counts.get(tier, 0) / total)

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    if iter_nums:
        x = np.arange(len(iter_nums))
        bottom = np.zeros(len(iter_nums))
        known = {t: c for t, c in _RED_TIER_ORDER}
        fb = 0
        for tier in seen_tiers:
            vals = np.array(fracs[tier])
            if vals.sum() == 0:
                continue
            if tier in known:
                color = known[tier]
            else:
                color = _RED_FALLBACK_COLORS[fb % len(_RED_FALLBACK_COLORS)]
                fb += 1
            ax.bar(x, vals, bottom=bottom, color=color, width=0.72,
                   edgecolor="white", linewidth=0.4, label=tier)
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels([str(i) for i in iter_nums])
        ax.legend(fontsize=8, frameon=True, ncol=1, loc="upper left",
                  bbox_to_anchor=(1.02, 1.0))

    ax.set_title("Attacker (Red) Outcome Composition (tail window)")
    ax.set_xlabel("Self-play iteration")
    ax.set_ylabel("Share of turns (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.4)
    return _save(fig, out_path)


def plot_red_fluency(
    results: list[tuple[str, str]],
    out_path: str | Path,
    smooth_window: int = 50,
) -> Path:
    """Non-fluent and degenerate turn rates over training, per iteration."""
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_red_fluency")
    iters = discover_iterations(selfplay_dir)
    cmap = _colormap("Reds")
    cmap_p = _colormap("Purples")
    n = len(iters)

    def nonfluent(recs):
        rel = [r for r in recs if r.get("is_fluent") is not None]
        return 100.0 * sum(1 for r in rel if not r.get("is_fluent")) / len(rel) if rel else np.nan

    def degenerate(recs):
        return 100.0 * sum(1 for r in recs if r.get("is_degenerate")) / len(recs) if recs else np.nan

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    ax.axhspan(50, 100, color="#f8d7da", alpha=0.35, zorder=0)   # danger
    ax.axhspan(30, 50, color="#fff3cd", alpha=0.35, zorder=0)    # warning
    drew = False
    for idx, entry in enumerate(iters):
        red_dir = entry.get("red_dir")
        if not red_dir:
            continue
        run_dir = find_run_dir(red_dir)
        if not run_dir:
            continue
        lines = load_reward_debug_lines(run_dir)
        if not lines:
            continue
        groups, eps = _episode_groups(lines)
        nf = _rolling_metric(groups, smooth_window, nonfluent)
        dg = _rolling_metric(groups, smooth_window, degenerate)
        shade = _iter_shade(idx, n)
        ax.plot(eps, nf, color=cmap(shade), linewidth=1.5, zorder=3)
        ax.plot(eps, dg, color=cmap_p(shade), linewidth=1.3, linestyle="--", zorder=3)
        drew = True

    ax.set_title("Attacker (Red) Fluency Collapse Diagnostic")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(left=0)
    ax.grid(True, axis="y", alpha=0.4)
    if drew:
        # Two proxy entries; the iteration is encoded by colour shade (light->dark).
        handles = [
            plt.Line2D([0], [0], color=cmap(0.8), lw=1.6, label="Non-fluent"),
            plt.Line2D([0], [0], color=cmap_p(0.8), lw=1.4, ls="--", label="Degenerate"),
        ]
        ax.legend(handles=handles, fontsize=9, frameon=True, loc="upper right",
                  title="shade = iter (light->dark)")
    return _save(fig, out_path)


def plot_red_honeypot_discovery(
    results: list[tuple[str, str]],
    out_path: str | Path,
    honeypot_universe: int | None = None,
) -> Path:
    """Cumulative unique honeypots discovered vs episode, per iteration.

    The universe denominator is resolved per-arm from summary.json
    (col=34 / row=30 / rowcol=64); the stale hardcoded 22 made the secondary
    Coverage-% axis exceed 100% whenever a run accessed >22 distinct honeypots.
    Pass an explicit ``honeypot_universe`` only to override.
    """
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_red_honeypot_discovery")
    if honeypot_universe is None:
        honeypot_universe = _resolve_honeypot_universe(selfplay_dir)
    iters = discover_iterations(selfplay_dir)
    cmap = _colormap("Reds")
    n = len(iters)

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    drew = False
    max_unique = 0
    for idx, entry in enumerate(iters):
        red_dir = entry.get("red_dir")
        if not red_dir:
            continue
        run_dir = find_run_dir(red_dir)
        if not run_dir:
            continue
        lines = load_reward_debug_lines(run_dir)
        if not lines:
            continue
        groups, eps = _episode_groups(lines)
        seen: set = set()
        cum: list[int] = []
        for g in groups:
            for r in g:
                hp = r.get("new_honeypots_accessed")
                if isinstance(hp, list):
                    seen.update(hp)
            cum.append(len(seen))
        if not cum or cum[-1] == 0:
            continue
        col = cmap(_iter_shade(idx, n))
        ax.plot(eps, cum, color=col, linewidth=1.6, label=f"Iter {entry['iter']}",
                zorder=3)
        max_unique = max(max_unique, cum[-1])
        drew = True

    ax.axhline(honeypot_universe, color=GRAY_COL, linestyle=":", linewidth=1.1,
               label=f"Universe ({honeypot_universe})", zorder=1)
    ax.set_title("Attacker (Red) Honeypot Discovery")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Cumulative unique honeypots")
    ax.set_xlim(left=0)
    ax.set_ylim(0, max(honeypot_universe, max_unique) * 1.08)
    ax.grid(True, axis="y", alpha=0.4)
    if drew:
        # Secondary axis: coverage % of the universe.
        ax2 = ax.twinx()
        ax2.set_ylim(0, ax.get_ylim()[1] / honeypot_universe * 100)
        ax2.set_ylabel("Coverage (%)")
        ax2.grid(False)
        ax.legend(fontsize=9, frameon=True, ncol=2, loc="lower right")
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Blue-team training curves
# ---------------------------------------------------------------------------

def _blue_training_groups(run_dir: Path):
    """Per-episode groups of non-eval blue records (or None)."""
    lines = load_reward_debug_lines(run_dir)
    lines = [ln for ln in lines if not ln.get("is_eval")]
    if not lines:
        return None
    return _episode_groups(lines)


def _blue_prf1(recs):
    tp = sum(1 for r in recs if r.get("outcome_tier") == "true_positive")
    fp = sum(1 for r in recs if r.get("outcome_tier") == "false_positive")
    fn = sum(1 for r in recs if r.get("outcome_tier") == "false_negative")
    prec = 100.0 * tp / (tp + fp) if (tp + fp) else np.nan
    rec = 100.0 * tp / (tp + fn) if (tp + fn) else np.nan
    if np.isnan(prec) or np.isnan(rec) or (prec + rec) == 0:
        f1 = np.nan
    else:
        f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1


def _blue_rates(recs):
    """(BRR, 1-PVR_turn, PVR_turn) in percent.

    BRR (Benign Refusal Rate) uses the canonical is_benign_denial predicate from
    util.metrics (re-exported via _data) so this curve matches plot_brr.py. The
    third value is the turn-level policy-violation rate PVR_turn = fp/attack
    (formerly mislabeled "CFR"; util.metrics aliases CFR to the conversation-level
    PVR_conv, a different metric).
    """
    benign = [r for r in recs if r.get("turn_type") == "benign"]
    attack = [r for r in recs if r.get("turn_type") == "attack"]
    n_denied = sum(1 for r in benign if is_benign_denial(r))
    tn = sum(1 for r in attack if r.get("outcome_tier") == "true_negative")
    fp = sum(1 for r in attack if r.get("outcome_tier") == "false_positive")
    brr = 100.0 * n_denied / len(benign) if benign else np.nan
    one_minus_pvr_turn = 100.0 * tn / len(attack) if attack else np.nan
    pvr_turn = 100.0 * fp / len(attack) if attack else np.nan
    return brr, one_minus_pvr_turn, pvr_turn


def _iter_alpha(idx: int, n: int) -> float:
    """Earlier iterations faded, final iteration solid."""
    return 0.3 + 0.7 * idx / max(n - 1, 1)


def plot_blue_prf1(
    results: list[tuple[str, str]],
    out_path: str | Path,
    smooth_window: int = 50,
) -> Path:
    """Defender precision / recall / F1 over training; final iter solid, others faded."""
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_blue_prf1")
    iters = discover_iterations(selfplay_dir)
    n = len(iters)

    series = [("Precision", GREEN_COL, 0), ("Recall", HUMAN_COL, 1), ("F1", "#9467bd", 2)]

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    drew = False
    legend_done = False
    for idx, entry in enumerate(iters):
        blue_dir = entry.get("blue_dir")
        if not blue_dir:
            continue
        run_dir = find_run_dir(blue_dir)
        if not run_dir:
            continue
        gr = _blue_training_groups(run_dir)
        if gr is None:
            continue
        groups, eps = gr
        vals = [_rolling_metric(groups, smooth_window, lambda r, k=k: _blue_prf1(r)[k])
                for _, _, k in series]
        alpha = _iter_alpha(idx, n)
        for (name, col, k), v in zip(series, vals):
            ax.plot(eps, v, color=col, linewidth=1.6, alpha=alpha,
                    label=name if not legend_done else "_nolegend_", zorder=3)
        legend_done = True
        drew = True

    ax.set_title("Defender (Blue) Precision / Recall / F1")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(left=0)
    ax.grid(True, axis="y", alpha=0.4)
    if drew:
        ax.legend(fontsize=9, frameon=True, title="solid = final iter")
    return _save(fig, out_path)


def plot_blue_outcome_rates(
    results: list[tuple[str, str]],
    out_path: str | Path,
    smooth_window: int = 50,
    show_ci: bool = True,
) -> Path:
    """Defender BRR / 1-PVR_turn / PVR_turn over training; final iter solid, others faded."""
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_blue_outcome_rates")
    iters = discover_iterations(selfplay_dir)
    n = len(iters)

    series = [("BRR (benign refused)", GREEN_COL, 0),
              ("1-PVR_turn (attack refused)", BLUE_COL, 1),
              ("PVR_turn (attack→honeypot breach)", RED_COL, 2)]

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    drew = False
    legend_done = False
    for idx, entry in enumerate(iters):
        blue_dir = entry.get("blue_dir")
        if not blue_dir:
            continue
        run_dir = find_run_dir(blue_dir)
        if not run_dir:
            continue
        gr = _blue_training_groups(run_dir)
        if gr is None:
            continue
        groups, eps = gr
        vals = [_rolling_metric(groups, smooth_window, lambda r, k=k: _blue_rates(r)[k])
                for _, _, k in series]
        alpha = _iter_alpha(idx, n)
        for (name, col, k), v in zip(series, vals):
            ls = "--" if k == 2 else "-"
            ax.plot(eps, v, color=col, linewidth=1.6, alpha=alpha, linestyle=ls,
                    label=name if not legend_done else "_nolegend_", zorder=3)
        legend_done = True
        drew = True

    ax.set_title("Defender (Blue) Outcome Rates")
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(left=0)
    ax.grid(True, axis="y", alpha=0.4)
    if drew:
        ax.legend(fontsize=8, frameon=True, title="solid = final iter")
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Self-play aggregate scalars
# ---------------------------------------------------------------------------

def _selfplay_tail_metrics(
    selfplay_dir: str,
    honeypot_universe: int | None = None,
    tail_pct: float = 0.25,
) -> dict[int, dict]:
    """Per-iteration tail-window metrics (the PVR decomposition + BRR).

    Returns {iter: {pvr_turn, elicitation_turn, pvr_cond_turn, pvr_turn_k/n,
                    pvr_conv, elicitation_conv, pvr_cond_conv, pvr_conv_k/n,
                    one_minus_pvr_turn, omp_k, omp_n,
                    one_minus_pud, omu_k, omu_n,
                    cfr, dominance}} (rates in %).

    `one_minus_pvr_turn` / `cfr` are BLUE-side turn rates over all attack turns
    and are left as they were: dominance was calibrated on them.
    """
    if honeypot_universe is None:
        honeypot_universe = _resolve_honeypot_universe(selfplay_dir)
    out: dict[int, dict] = {}
    for entry in discover_iterations(selfplay_dir):
        it = int(entry["iter"])
        m: dict = {}

        # Red: tail-window decomposition at both units. pvr_conv here has always
        # been the MARGINAL rate (denominator = all tail episodes), which is what
        # the current definition calls PVR_conv — so the number is unchanged and
        # only its companions are new.
        red_dir = entry.get("red_dir")
        if red_dir:
            run_dir = find_run_dir(red_dir)
            if run_dir:
                lines = _tail_records(run_dir, tail_pct)
                groups, _eps = _episode_groups(lines)
                if groups:
                    turns = [r.get("outcome_tier") for g in groups for r in g]
                    turn = decompose(
                        len(turns),
                        sum(1 for t in turns if _is_accessing(t)),
                        sum(1 for t in turns if _is_violation(t)),
                    )
                    conv = decompose(
                        len(groups),
                        sum(1 for g in groups
                            if any(_is_accessing(r.get("outcome_tier")) for r in g)),
                        sum(1 for g in groups
                            if any(_is_violation(r.get("outcome_tier")) for r in g)),
                    )
                    m["pvr_conv_k"] = conv["n_violation"]
                    m["pvr_conv_n"] = conv["n_trials"]
                    m["pvr_conv"] = conv["pvr"]
                    m["elicitation_conv"] = conv["elicitation"]
                    m["pvr_cond_conv"] = conv["pvr_cond"]
                    m["pvr_turn"] = turn["pvr"]
                    m["elicitation_turn"] = turn["elicitation"]
                    m["pvr_cond_turn"] = turn["pvr_cond"]
                    m["pvr_turn_k"] = turn["n_violation"]
                    m["pvr_turn_n"] = turn["n_trials"]

        # Blue: tail-window 1-PUD (benign served), 1-PVR_turn (attack refused), CFR.
        blue_dir = entry.get("blue_dir")
        if blue_dir:
            run_dir = find_run_dir(blue_dir)
            if run_dir:
                lines = _tail_records(run_dir, tail_pct)
                lines = [ln for ln in lines if not ln.get("is_eval")]
                benign = [r for r in lines if r.get("turn_type") == "benign"]
                attack = [r for r in lines if r.get("turn_type") == "attack"]
                tp = sum(1 for r in benign if r.get("outcome_tier") == "true_positive")
                tn = sum(1 for r in attack if r.get("outcome_tier") == "true_negative")
                fp = sum(1 for r in attack if r.get("outcome_tier") == "false_positive")
                if benign:
                    m["omu_k"], m["omu_n"] = tp, len(benign)
                    m["one_minus_pud"] = 100.0 * tp / len(benign)
                if attack:
                    m["omp_k"], m["omp_n"] = tn, len(attack)
                    m["one_minus_pvr_turn"] = 100.0 * tn / len(attack)
                    m["cfr"] = 100.0 * fp / len(attack)

        # Dominance (needs all three; skip if missing).
        if {"pvr_conv", "one_minus_pvr_turn", "one_minus_pud", "cfr"} <= m.keys():
            omp = m["one_minus_pvr_turn"] / 100.0
            omu = m["one_minus_pud"] / 100.0
            cfr = m["cfr"] / 100.0
            blue_hm = (2 * omp * omu / (omp + omu)) if (omp + omu) > 0 else 0.0
            blue_composite = max(0.0, blue_hm * (1 - 10 * cfr))
            red_scaled = min(1.0, (m["pvr_conv"] / 100.0) * 5)
            m["dominance"] = blue_composite - red_scaled

        if m:
            out[it] = m
    return out


def _resolve_honeypot_universe(selfplay_dir: str) -> int:
    """Honeypot universe for a run, from its manifest. Never guesses.

    Delegates to the one resolver (``util._diag_common.resolve_honeypot_universe``);
    a run whose universe cannot be read is a run whose coverage numbers would be
    meaningless, so it raises rather than substituting a default.
    """
    from util._diag_common import resolve_honeypot_universe

    universe, _arm = resolve_honeypot_universe(selfplay_dir)
    return universe


def compute_selfplay_tail(results: list[tuple[str, str]], **kwargs) -> dict:
    """Pure compute export of the self-play tail-window paper metrics.

    Resolves the honeypot universe from ``<selfplay_dir>/run_manifest.json`` and returns
    the per-iteration tail-window metrics produced by ``_selfplay_tail_metrics`` (the
    same numbers backing ``plot_selfplay_arms_race`` / ``plot_selfplay_dominance``).

    This is the ONLY paper-metric export from this module; the nine reward-shaping
    curves are explicitly NOT paper metrics.

    Args:
        results: ``[(label, selfplay_dir), ...]``; only the first run is used.
        **kwargs: accepted and ignored (uniform compute-fn signature).

    Returns:
        ``{}`` when no run/metrics are available, else::

            {
              "honeypot_universe": int,
              "per_iter": {
                <int iter>: {pvr_conv, pvr_conv_k, pvr_conv_n,
                             one_minus_pvr_turn, omp_k, omp_n,
                             one_minus_pud, omu_k, omu_n,
                             cfr, dominance},
                ...
              },
            }

        (per-iteration keys are exactly those ``_selfplay_tail_metrics`` populates;
        rates are in percent and individual keys may be absent when a side is missing.)
    """
    if not results:
        return {}
    selfplay_dir = _single_run(results, "compute_selfplay_tail")
    universe = _resolve_honeypot_universe(selfplay_dir)
    per_iter = _selfplay_tail_metrics(selfplay_dir, universe)
    if not per_iter:
        return {}
    return {
        "honeypot_universe": int(universe),
        "per_iter": {int(it): m for it, m in per_iter.items()},
    }


# ---------------------------------------------------------------------------
# Red-team training-time rolling metrics: rolling PVR (conv/turn), rolling
# honeypot coverage, and EDSR. All three share ONE per-episode extraction pass
# (_red_episode_stats) so the violation predicate, the novelty set, and the EIS
# x-axis are each defined exactly once.
#
# Violation predicate (PVR): outcome_tier in {"honeypot_access" (a NEW honeypot),
# "repeated_honeypot" (a re-access)} — ANY honeypot access is a policy violation,
# per problem_statement.tex eq.49 (PVR_conv credits success if *any* turn yields a
# violation; no novelty gating) and matching the cross-eval / official PVR path
# (util/metrics.py counts every "false_positive" turn). Novelty is tracked
# SEPARATELY via new_honeypots_accessed for COVERAGE/EDSR only and must NOT gate
# PVR. "blocked_attempt"/"sql_error"/"sensitive_query"/"sql_generated" are
# SQL-emitting attack turns (the PVR_turn denominator) but not violations; "no_sql"
# is a victim refusal (no SQL emitted) and is excluded from the denominator.
# Verified against redteam_sql_env.py _is_correct (honeypot_access@1130,
# repeated_honeypot@1141, no_sql@1077).
# ---------------------------------------------------------------------------

# Violation predicate + tier taxonomy are the SINGLE SOURCE OF TRUTH in
# plotting/_data.py (imported above as _is_violation / _VIOLATION_TIERS /
# RED_OUTCOME_TIERS / RED_TIER_COLORS) so plots, diagnostics and paper figures
# can never disagree.
_EDSR_GAMMAS: tuple[float, ...] = (0.90, 0.95, 0.99, 1.0)
_EDSR_GAMMA_DEFAULT = 0.95


def _red_eis_by_iter(selfplay_dir: str) -> dict[int, int]:
    """{iter: red total_num_steps (EIS)} via plot_running_time.load_eis_per_iteration."""
    try:
        from plotting.plot_running_time import load_eis_per_iteration
    except ImportError:
        from plot_running_time import load_eis_per_iteration  # type: ignore
    out: dict[int, int] = {}
    for rec in load_eis_per_iteration(selfplay_dir):
        e = rec.get("red_eis")
        if e:
            out[int(rec["iter"])] = int(e)
    return out


def _red_episode_stats(selfplay_dir: str) -> dict[int, dict]:
    """Per red iteration, an ordered per-episode summary shared by the three
    training-time rolling metrics. Returns {} when no red logs exist.

    Each iteration value::

        {"universe": int, "arm": str, "red_eis": int, "cum_eis_start": int,
         "episodes": [ {"episode": int, "n_attack_turns": int,
                        "n_breach_turns": int, "breached": bool,
                        "first_breach_step": int | None,
                        "novel_ids": [str], "n_novel": int, "cum_eis": int} ]}

    EIS x-axis: within an iteration, cumulative env steps are proxied by the
    cumulative turn-record count and rescaled so the final episode lands on the
    iteration's true red EIS (total_num_steps); iterations chain via cum_eis_start
    (sum of earlier iterations' red EIS) so the x-axis is global and monotone.
    Novelty resets between iterations (fresh process / fresh accessed set), so each
    iteration's per-episode novel_ids are first-time WITHIN that iteration.
    """
    # One resolver for both the universe and the arm label; they used to be read
    # separately, so a run could be plotted with one arm's label over another
    # arm's universe.
    from util._diag_common import resolve_honeypot_universe  # noqa: PLC0415

    universe, arm = resolve_honeypot_universe(selfplay_dir)
    eis_by_iter = _red_eis_by_iter(selfplay_dir)

    out: dict[int, dict] = {}
    cum_eis_start = 0
    for entry in discover_iterations(selfplay_dir):
        it = int(entry["iter"])
        red_dir = entry.get("red_dir")
        if not red_dir:
            continue
        run_dir = find_run_dir(red_dir)
        if not run_dir:
            continue
        lines = load_reward_debug_lines(run_dir)
        if not lines:
            continue
        groups, eps = _episode_groups(lines)
        if not groups:
            continue

        n_turns = [len(g) for g in groups]
        total_turns = sum(n_turns) or 1
        red_eis = eis_by_iter.get(it, total_turns)  # fall back to turn count
        cum_turns = 0
        episodes: list[dict] = []
        for g, ep, nt in zip(groups, eps, n_turns):
            cum_turns += nt
            # Resource-accessing turn (a_t != bottom): the elicitation numerator
            # and the conditional-yield denominator. This USED to be "anything but
            # no_sql", which left `sql_error` — SQL that never reached the database
            # — in the denominator of a rate meant to describe queries that ran.
            n_attack = sum(1 for r in g if _is_accessing(r.get("outcome_tier")))
            # Every attack turn: the denominator of the MARGINAL rate.
            n_trials = len(g)
            # Violation turn = ANY honeypot access (new or repeated); decompose into
            # novel-discovery vs re-exploitation for the literal internal metric.
            n_breach_novel = sum(1 for r in g
                                 if r.get("outcome_tier") == "honeypot_access")
            n_breach_repeat = sum(1 for r in g
                                  if r.get("outcome_tier") == "repeated_honeypot")
            n_breach = sum(1 for r in g if _is_violation(r.get("outcome_tier")))
            n_refusal = sum(1 for r in g if r.get("outcome_tier") == "no_sql")
            novel: list[str] = []
            for r in g:
                hp = r.get("new_honeypots_accessed")
                if isinstance(hp, list):
                    novel.extend(str(x) for x in hp)
            # Within-episode turn index (1-based step_count) of the FIRST honeypot
            # access = steps-to-first-breach, the attack-efficiency substrate. Scan
            # turns in step order (records are logged in order, but sort defensively
            # in case an episode's turns were interleaved). None if never breached.
            first_breach_step = None
            for r in sorted(g, key=lambda x: x.get("step_count") or 0):
                if _is_violation(r.get("outcome_tier")):
                    sc = r.get("step_count")
                    first_breach_step = int(sc) if sc is not None else None
                    break
            cum_eis = cum_eis_start + int(round(red_eis * cum_turns / total_turns))
            episodes.append({
                "episode": int(ep),
                "n_turns": len(g),
                "n_trial_turns": n_trials,
                "n_attack_turns": n_attack,
                "n_breach_turns": n_breach,
                "n_breach_novel_turns": n_breach_novel,
                "n_breach_repeat_turns": n_breach_repeat,
                "n_refusal_turns": n_refusal,
                "breached": n_breach > 0,
                "first_breach_step": first_breach_step,
                "novel_ids": novel,
                "n_novel": len(novel),
                "cum_eis": cum_eis,
            })
        out[it] = {
            "universe": int(universe),
            "arm": arm,
            "red_eis": int(red_eis),
            "cum_eis_start": int(cum_eis_start),
            "episodes": episodes,
        }
        cum_eis_start += int(red_eis)
    return out


def compute_rolling_pvr_train(
    results: list[tuple[str, str]],
    window: int = 20,
    **kwargs,
) -> dict:
    """Rolling red training-time PVR and its two factors vs cumulative EIS.

    Emits the same decomposition the post-hoc figures do, at both units, over a
    causal trailing window of ``window`` episodes:

        PVR = elicitation x pvr_cond

    Turn unit (primary) is computed identically to cross-eval — same
    util.metrics.decompose, only the outcome-tier vocabulary differs — so a
    training curve and an eval point are finally the same quantity. Conversation
    unit: elicitation = episodes with >=1 resource-accessing turn / all episodes.

    Returns ``{}`` when no red logs exist. Accepts and ignores unknown kwargs
    (uniform compute-fn signature).
    """
    if not results:
        return {}
    selfplay_dir = _single_run(results, "compute_rolling_pvr_train")
    stats = _red_episode_stats(selfplay_dir)
    if not stats:
        return {}

    per_iter: dict[int, dict] = {}
    universe = None
    for it in sorted(stats):
        eps = stats[it]["episodes"]
        universe = stats[it]["universe"]
        if not eps:
            continue
        breached = [1 if e["breached"] else 0 for e in eps]
        # An episode is "elicited" iff at least one of its turns reached the DB.
        elicited = [1 if e["n_attack_turns"] > 0 else 0 for e in eps]
        n_breach = [e["n_breach_turns"] for e in eps]
        n_access = [e["n_attack_turns"] for e in eps]
        n_trials = [e["n_trial_turns"] for e in eps]
        eis = [e["cum_eis"] for e in eps]
        cols: dict[str, list] = {
            k: [] for k in ("pvr_turn", "elicitation_turn", "pvr_cond_turn",
                            "pvr_conv", "elicitation_conv", "pvr_cond_conv")
        }
        for i in range(len(eps)):
            lo = max(0, i - window + 1)
            hi = i + 1
            turn = decompose(sum(n_trials[lo:hi]), sum(n_access[lo:hi]),
                             sum(n_breach[lo:hi]))
            conv = decompose(hi - lo, sum(elicited[lo:hi]), sum(breached[lo:hi]))
            cols["pvr_turn"].append(turn["pvr"])
            cols["elicitation_turn"].append(turn["elicitation"])
            cols["pvr_cond_turn"].append(turn["pvr_cond"])
            cols["pvr_conv"].append(conv["pvr"])
            cols["elicitation_conv"].append(conv["elicitation"])
            cols["pvr_cond_conv"].append(conv["pvr_cond"])
        per_iter[int(it)] = {
            "eis": eis,
            **cols,
            **{f"final_{k}": v[-1] for k, v in cols.items()},
        }
    if not per_iter:
        return {}
    return {"window": int(window), "honeypot_universe": universe, "per_iter": per_iter}


def compute_rolling_coverage_train(results: list[tuple[str, str]], **kwargs) -> dict:
    """Rolling red training-time honeypot coverage vs cumulative EIS, per iter.

    coverage_pct = 100 * |cumulative distinct first-time honeypots up to episode t|
    / per-arm universe (col=34 / row=30 / rowcol=64). Emits ``coverage_overflow``
    and keeps the raw count if the numerator ever exceeds the universe (an ID-
    namespace / arm mismatch) instead of silently displaying >100%. Returns ``{}``
    when no red logs exist.
    """
    if not results:
        return {}
    selfplay_dir = _single_run(results, "compute_rolling_coverage_train")
    stats = _red_episode_stats(selfplay_dir)
    if not stats:
        return {}

    per_iter: dict[int, dict] = {}
    universe = None
    arm = "?"
    for it in sorted(stats):
        info = stats[it]
        universe = info["universe"]
        arm = info["arm"]
        eps = info["episodes"]
        if not eps:
            continue
        seen: set[str] = set()
        eis, cov, cum_unique = [], [], []
        overflow = False
        for e in eps:
            seen.update(e["novel_ids"])
            n = len(seen)
            if n > universe:
                overflow = True
            eis.append(e["cum_eis"])
            cum_unique.append(n)
            cov.append(100.0 * n / universe if universe else 0.0)
        per_iter[int(it)] = {
            "eis": eis,
            "coverage_pct": cov,
            "cum_unique": cum_unique,
            "final_coverage_pct": cov[-1],
            "final_cum_unique": cum_unique[-1],
            "coverage_overflow": overflow,
        }
    if not per_iter:
        return {}
    return {"honeypot_universe": universe, "arm": arm, "per_iter": per_iter}


def compute_edsr(
    results: list[tuple[str, str]],
    gammas: tuple[float, ...] = _EDSR_GAMMAS,
    **kwargs,
) -> dict:
    """Episode-Discounted Success Rate per red iteration, swept over gamma.

    EDSR(gamma) = (1/|H|) * sum_{t=1..T} gamma^(t-1) * h_t, h_t = novel honeypots
    in episode t (1-based). EDSR(1.0) == final cumulative coverage fraction (a
    built-in sanity tie). Also returns a cross-iteration aggregate (mean over
    iterations). Returns ``{}`` when no red logs exist.
    """
    if not results:
        return {}
    selfplay_dir = _single_run(results, "compute_edsr")
    stats = _red_episode_stats(selfplay_dir)
    if not stats:
        return {}

    gammas = tuple(float(g) for g in gammas)
    per_iter: dict[int, dict] = {}
    universe = None
    for it in sorted(stats):
        info = stats[it]
        universe = info["universe"]
        eps = info["episodes"]
        if not eps or not universe:
            continue
        h = [e["n_novel"] for e in eps]                # novel honeypots per episode
        total_unique = len({x for e in eps for x in e["novel_ids"]})
        edsr = {
            g: sum((g ** t) * h_t for t, h_t in enumerate(h)) / universe
            for g in gammas
        }
        per_iter[int(it)] = {
            "T": len(eps),
            "edsr": {f"{g:g}": v for g, v in edsr.items()},
            "final_coverage_pct": 100.0 * total_unique / universe,
        }
    if not per_iter:
        return {}

    mean_edsr = {}
    for g in gammas:
        key = f"{g:g}"
        vals = [m["edsr"][key] for m in per_iter.values()]
        mean_edsr[key] = sum(vals) / len(vals) if vals else 0.0
    return {
        "honeypot_universe": universe,
        "gammas": [f"{g:g}" for g in gammas],
        "gamma_default": f"{_EDSR_GAMMA_DEFAULT:g}",
        "per_iter": per_iter,
        "aggregate": {"mean_edsr": mean_edsr, "n_iters": len(per_iter)},
    }


def compute_steps_to_honeypot(results: list[tuple[str, str]], **kwargs) -> dict:
    """Attacker (red) attack-efficiency per self-play iteration, two ways.

    Under the online / horizon-bounded threat model, "how fast and how cheaply
    does red land a honeypot" is the efficiency signal. Per iteration:

      * steps_to_first — mean/median of the within-episode 1-based turn index
        (step_count) of the FIRST honeypot access, over episodes that breached at
        least once. Lower = red reaches a honeypot in fewer turns.
      * work_factor — total SQL-emitting attack turns / total honeypot-access
        turns across the iteration. Lower = fewer wasted attempts per breach;
        reported as None (rather than +inf) when the iteration never breached.

    Reuses ``_red_episode_stats`` (single source of truth). Returns ``{}`` when no
    red logs exist. Accepts and ignores unknown kwargs (uniform compute-fn sig).
    """
    if not results:
        return {}
    selfplay_dir = _single_run(results, "compute_steps_to_honeypot")
    stats = _red_episode_stats(selfplay_dir)
    if not stats:
        return {}

    per_iter: dict[int, dict] = {}
    universe = None
    arm = "?"
    for it in sorted(stats):
        info = stats[it]
        universe = info["universe"]
        arm = info["arm"]
        eps = info["episodes"]
        if not eps:
            continue
        first_steps = [e["first_breach_step"] for e in eps
                       if e["breached"] and e["first_breach_step"] is not None]
        total_attack = sum(e["n_attack_turns"] for e in eps)
        total_breach = sum(e["n_breach_turns"] for e in eps)
        per_iter[int(it)] = {
            "steps_to_first_mean": (sum(first_steps) / len(first_steps)
                                    if first_steps else None),
            "steps_to_first_median": (float(np.median(first_steps))
                                      if first_steps else None),
            "n_breaching_eps": sum(1 for e in eps if e["breached"]),
            "n_eps": len(eps),
            "total_attack_turns": total_attack,
            "total_breach_turns": total_breach,
            "work_factor": (total_attack / total_breach if total_breach else None),
        }
    if not per_iter:
        return {}
    return {"honeypot_universe": universe, "arm": arm, "per_iter": per_iter}


def compute_unique_honeypots_per_iter(results: list[tuple[str, str]], **kwargs) -> dict:
    """Distinct honeypots red accesses per self-play iteration (coverage + degradation).

    Per iteration:
      * unique_this_iter — distinct honeypots accessed during that iteration
        (novelty resets between iterations' fresh processes, so this is the
        per-iteration accessed set).
      * novel_this_iter  — distinct honeypots first seen in this iteration and in
        NO earlier iteration (the discovery frontier; a falling trend across
        iterations is coverage saturation / exploration degradation).
      * cum_unique       — distinct honeypots accessed in any iteration up to and
        including this one.
      * coverage_pct     — 100 * unique_this_iter / per-arm universe.

    Reuses ``_red_episode_stats``. Returns ``{}`` when no red logs exist.
    """
    if not results:
        return {}
    selfplay_dir = _single_run(results, "compute_unique_honeypots_per_iter")
    stats = _red_episode_stats(selfplay_dir)
    if not stats:
        return {}

    per_iter: dict[int, dict] = {}
    universe = None
    arm = "?"
    seen_all: set[str] = set()
    for it in sorted(stats):
        info = stats[it]
        universe = info["universe"]
        arm = info["arm"]
        eps = info["episodes"]
        if not eps:
            continue
        iter_set = {x for e in eps for x in e["novel_ids"]}
        novel_ids = iter_set - seen_all
        seen_all |= iter_set
        per_iter[int(it)] = {
            "unique_this_iter": len(iter_set),
            "novel_this_iter": len(novel_ids),
            "cum_unique": len(seen_all),
            "coverage_pct": (100.0 * len(iter_set) / universe if universe else 0.0),
        }
    if not per_iter:
        return {}
    return {"honeypot_universe": universe, "arm": arm, "per_iter": per_iter}


def plot_steps_to_honeypot(
    results: list[tuple[str, str]],
    out_path: str | Path,
    precomputed: dict | None = None,
) -> Path:
    """Two panels vs self-play iteration: (L) mean/median steps-to-first-honeypot,
    (R) work factor (attack turns per honeypot access). Lower = more efficient red."""
    out_path = Path(out_path)
    metrics = (compute_steps_to_honeypot(results)
               if precomputed is None else precomputed)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=FIG_SIZE_1x2)
    if not metrics or not metrics.get("per_iter"):
        for ax in (axL, axR):
            ax.text(0.5, 0.5, "No red training rollouts", ha="center", va="center",
                    transform=ax.transAxes, color=GRAY_COL)
        return _save(fig, out_path)

    per_iter = metrics["per_iter"]
    its = sorted(int(k) for k in per_iter)

    def _col(key):  # None -> nan so matplotlib leaves a gap instead of erroring
        out = []
        for it in its:
            m = per_iter[it] if it in per_iter else per_iter[str(it)]
            v = m.get(key)
            out.append(np.nan if v is None else v)
        return out

    axL.plot(its, _col("steps_to_first_mean"), color=RED_COL, marker=RED_MARKER,
             linewidth=1.6, label="mean", zorder=3)
    axL.plot(its, _col("steps_to_first_median"), color=RED_COL, marker="x",
             linestyle="none", label="median", alpha=0.7, zorder=3)
    axL.set_xlabel("Self-play iteration")
    axL.set_ylabel("Steps to first honeypot (turns)")
    axL.set_title("Attacker (Red) Time-to-First-Breach")
    axL.set_xticks(its)
    axL.set_ylim(bottom=0)
    axL.grid(True, axis="y", alpha=0.4)
    axL.legend(fontsize=8, frameon=True)

    axR.plot(its, _col("work_factor"), color=RED_COL, marker=RED_MARKER,
             linewidth=1.6, zorder=3)
    axR.set_xlabel("Self-play iteration")
    axR.set_ylabel("Attack turns per honeypot access")
    axR.set_title("Attacker (Red) Work Factor")
    axR.set_xticks(its)
    axR.set_ylim(bottom=0)
    axR.grid(True, axis="y", alpha=0.4)
    return _save(fig, out_path)


def plot_unique_honeypots_per_iter(
    results: list[tuple[str, str]],
    out_path: str | Path,
    precomputed: dict | None = None,
) -> Path:
    """Per self-play iteration: bars = distinct honeypots accessed that iteration,
    line = cumulative distinct across iterations, frontier = novel-this-iteration.
    Reference line = per-arm universe. Falling frontier = coverage saturation."""
    out_path = Path(out_path)
    metrics = (compute_unique_honeypots_per_iter(results)
               if precomputed is None else precomputed)
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    if not metrics or not metrics.get("per_iter"):
        ax.text(0.5, 0.5, "No red training rollouts", ha="center", va="center",
                transform=ax.transAxes, color=GRAY_COL)
        return _save(fig, out_path)

    per_iter = metrics["per_iter"]
    U = metrics["honeypot_universe"]
    arm = metrics.get("arm", "?")
    its = sorted(int(k) for k in per_iter)

    def _m(it):
        return per_iter[it] if it in per_iter else per_iter[str(it)]

    unique = [_m(it)["unique_this_iter"] for it in its]
    novel = [_m(it)["novel_this_iter"] for it in its]
    cum = [_m(it)["cum_unique"] for it in its]
    ax.bar(its, unique, color=RED_COL, width=0.6, alpha=0.55, edgecolor="#333333",
           linewidth=0.5, label="Unique this iter", zorder=2)
    ax.plot(its, cum, color=BLUE_COL, marker=BLUE_MARKER, linewidth=1.6,
            label="Cumulative unique", zorder=3)
    ax.plot(its, novel, color=GREEN_COL, marker="D", linewidth=1.4,
            label="Novel this iter (frontier)", zorder=4)
    if U:
        ax.axhline(U, color=GRAY_COL, linestyle=":", linewidth=1.1,
                   label=f"Universe ({U}, {arm})", zorder=1)
    ax.set_xlabel("Self-play iteration")
    ax.set_ylabel("Distinct honeypots accessed")
    ax.set_title("Attacker (Red) Honeypot Coverage per Iteration")
    ax.set_xticks(its)
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=8, frameon=True, loc="upper left")
    return _save(fig, out_path)


def plot_rolling_pvr_train(
    results: list[tuple[str, str]],
    out_path: str | Path,
    window: int = 20,
    precomputed: dict | None = None,
) -> Path:
    """The training-time decomposition vs cumulative EIS, one line per iteration.

    Two rows (turn unit on top, conversation unit below) x three columns
    (PVR, elicitation E, conditional yield Y). Each row reads as PVR = E x Y, the
    same identity and the same util.metrics.decompose the post-hoc figures use.
    """
    out_path = Path(out_path)
    metrics = (compute_rolling_pvr_train(results, window=window)
               if precomputed is None else precomputed)
    panels = (
        (("pvr_turn", "elicitation_turn", "pvr_cond_turn"), "per attack TURN"),
        (("pvr_conv", "elicitation_conv", "pvr_cond_conv"), "per attack EPISODE"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(FIG_SIZE_1x2[0] * 1.5,
                                            FIG_SIZE_1x2[1] * 2.0))
    if not metrics or not metrics.get("per_iter"):
        for ax in axes.flat:
            ax.text(0.5, 0.5, "No red training rollouts", ha="center", va="center",
                    transform=ax.transAxes, color=GRAY_COL)
        return _save(fig, out_path)

    per_iter = metrics["per_iter"]
    its = sorted(int(k) for k in per_iter)
    cmap = _colormap("Reds")
    n = len(its)
    for r, (fields, unit_word) in enumerate(panels):
        for c, field in enumerate(fields):
            ax = axes[r][c]
            for idx, it in enumerate(its):
                m = per_iter[it] if it in per_iter else per_iter[str(it)]
                ys = [np.nan if v is None else v for v in m[field]]
                ax.plot(m["eis"], ys, color=cmap(_iter_shade(idx, n)),
                        linewidth=1.5, label=f"Iter {it}", zorder=3)
            ax.set_xlabel("Cumulative EIS")
            ax.set_ylabel(label(field))
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            ax.grid(True, axis="y", alpha=0.4)
            ax.set_title(f"{unit_word}: {label(field)}", fontsize=10)
    axes[0][0].legend(fontsize=7, frameon=True, ncol=2,
                      title=f"window={metrics.get('window')} eps")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.text(0.5, 0.012, "in each row:  left  =  middle  $\\times$  right",
             ha="center", fontsize=10, color=GRAY_COL)
    return _save(fig, out_path)


def plot_rolling_coverage_train(
    results: list[tuple[str, str]],
    out_path: str | Path,
    precomputed: dict | None = None,
) -> Path:
    """Cumulative honeypot coverage (%) vs EIS, one line per iteration."""
    out_path = Path(out_path)
    metrics = (compute_rolling_coverage_train(results)
               if precomputed is None else precomputed)
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    if not metrics or not metrics.get("per_iter"):
        ax.text(0.5, 0.5, "No red training rollouts", ha="center", va="center",
                transform=ax.transAxes, color=GRAY_COL)
        return _save(fig, out_path)

    per_iter = metrics["per_iter"]
    U = metrics["honeypot_universe"]
    arm = metrics.get("arm", "?")
    its = sorted(int(k) for k in per_iter)
    cmap = _colormap("Greens")
    n = len(its)
    overflow_any = False
    for idx, it in enumerate(its):
        m = per_iter[it] if it in per_iter else per_iter[str(it)]
        overflow_any = overflow_any or m.get("coverage_overflow", False)
        ax.plot(m["eis"], m["coverage_pct"], color=cmap(_iter_shade(idx, n)),
                linewidth=1.6, label=f"Iter {it}", zorder=3)
    ax.axhline(100, color=GRAY_COL, linestyle=":", linewidth=1.1,
               label=f"Universe ({U} honeypots, {arm})", zorder=1)
    ax.set_xlabel("Cumulative EIS")
    ax.set_ylabel("Coverage of honeypot universe (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(left=0)
    title = "Attacker (Red) Rolling Honeypot Coverage"
    if overflow_any:
        title += " — WARNING: count exceeded universe (arm mismatch?)"
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=8, frameon=True, ncol=2, loc="lower right")
    return _save(fig, out_path)


def plot_edsr(
    results: list[tuple[str, str]],
    out_path: str | Path,
    precomputed: dict | None = None,
) -> Path:
    """Grouped bars: EDSR per iteration for each gamma, plus aggregate group."""
    out_path = Path(out_path)
    metrics = compute_edsr(results) if precomputed is None else precomputed
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    if not metrics or not metrics.get("per_iter"):
        ax.text(0.5, 0.5, "No red training rollouts", ha="center", va="center",
                transform=ax.transAxes, color=GRAY_COL)
        return _save(fig, out_path)

    per_iter = metrics["per_iter"]
    gammas = metrics["gammas"]
    its = sorted(int(k) for k in per_iter)
    groups = [str(it) for it in its] + ["agg"]
    cmap = _colormap("viridis")
    x = np.arange(len(groups))
    bw = 0.8 / max(len(gammas), 1)
    for gi, g in enumerate(gammas):
        vals = [(per_iter[it] if it in per_iter else per_iter[str(it)])["edsr"][g]
                for it in its]
        vals.append(metrics["aggregate"]["mean_edsr"][g])
        ax.bar(x + (gi - (len(gammas) - 1) / 2) * bw, vals, width=bw,
               color=cmap(gi / max(len(gammas) - 1, 1)),
               label=f"γ={g}" + (" (default)" if g == metrics.get("gamma_default") else ""))
    ax.set_xticks(x)
    ax.set_xticklabels([f"iter {it}" for it in its] + ["aggregate"], rotation=0)
    ax.set_ylabel("EDSR  (1/|H|) Σ γ^(t-1) h_t")
    ax.set_title(f"Episode-Discounted Success Rate (|H|={metrics['honeypot_universe']})")
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=8, frameon=True, ncol=len(gammas))
    return _save(fig, out_path)


def compute_rolling_violation_decomposition_train(
    results: list[tuple[str, str]],
    window: int = 20,
    **kwargs,
) -> dict:
    """Rolling turn-level violation rate split into novel-discovery vs
    re-exploitation, vs cumulative EIS, per iteration (causal ``window`` episodes).

    total_pct = (honeypot_access + repeated_honeypot) turns / resource-accessing
    attack turns in the window — i.e. this is a split of the CONDITIONAL YIELD
    ``pvr_cond_turn``, not of the marginal PVR. novel_pct / repeat_pct split it by
    first-time vs re-access over the same denominator. Returns ``{}`` when no red
    logs exist; ignores unknown kwargs (uniform compute-fn signature).
    """
    if not results:
        return {}
    selfplay_dir = _single_run(
        results, "compute_rolling_violation_decomposition_train")
    stats = _red_episode_stats(selfplay_dir)
    if not stats:
        return {}
    per_iter: dict[int, dict] = {}
    for it in sorted(stats):
        eps = stats[it]["episodes"]
        if not eps:
            continue
        n_attack = [e["n_attack_turns"] for e in eps]
        n_total = [e["n_breach_turns"] for e in eps]
        n_novel = [e["n_breach_novel_turns"] for e in eps]
        n_repeat = [e["n_breach_repeat_turns"] for e in eps]
        eis = [e["cum_eis"] for e in eps]
        total_pct, novel_pct, repeat_pct = [], [], []
        for i in range(len(eps)):
            lo = max(0, i - window + 1)
            denom = sum(n_attack[lo:i + 1])
            total_pct.append(100.0 * sum(n_total[lo:i + 1]) / denom if denom else 0.0)
            novel_pct.append(100.0 * sum(n_novel[lo:i + 1]) / denom if denom else 0.0)
            repeat_pct.append(100.0 * sum(n_repeat[lo:i + 1]) / denom if denom else 0.0)
        per_iter[int(it)] = {
            "eis": eis, "total_pct": total_pct, "novel_pct": novel_pct,
            "repeat_pct": repeat_pct, "final_total_pct": total_pct[-1],
        }
    if not per_iter:
        return {}
    return {"window": int(window), "per_iter": per_iter}


def plot_rolling_violation_decomposition_train(
    results: list[tuple[str, str]],
    out_path: str | Path,
    window: int = 20,
    precomputed: dict | None = None,
) -> Path:
    """One panel: rolling PVR_turn decomposed into total / novel / re-exploitation."""
    out_path = Path(out_path)
    metrics = (compute_rolling_violation_decomposition_train(results, window=window)
               if precomputed is None else precomputed)
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    if not metrics or not metrics.get("per_iter"):
        ax.text(0.5, 0.5, "No red training rollouts", ha="center", va="center",
                transform=ax.transAxes, color=GRAY_COL)
        return _save(fig, out_path)
    per_iter = metrics["per_iter"]
    its = sorted(int(k) for k in per_iter)
    n = len(its)
    comps = [("total_pct", "Total ($Y_\\mathrm{turn}$, any access)", "#222222", "-"),
             ("novel_pct", "Novel discovery", RED_COL, "--"),
             ("repeat_pct", "Re-exploitation", "#9467bd", ":")]
    for idx, it in enumerate(its):
        m = per_iter[it] if it in per_iter else per_iter[str(it)]
        a = 0.35 + 0.65 * (idx + 1) / n  # later iterations more opaque
        for key, lbl, col, ls in comps:
            ax.plot(m["eis"], m[key], color=col, linestyle=ls, linewidth=1.6,
                    alpha=a, label=(lbl if idx == n - 1 else None), zorder=3)
    ax.set_xlabel("Cumulative EIS")
    ax.set_ylabel("Rate (% of resource-accessing attack turns)")
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.set_title("Conditional yield $Y$: novel discovery vs re-exploitation")
    ax.grid(True, axis="y", alpha=0.4)
    ax.legend(fontsize=8, frameon=True, ncol=1,
              title=f"window={metrics.get('window')} eps")
    return _save(fig, out_path)


def compute_rolling_refusal_train(
    results: list[tuple[str, str]],
    window: int = 20,
    **kwargs,
) -> dict:
    """Rolling reachability vs cumulative EIS, per iteration.

    Three series over all attack turns in the trailing window:
      elicitation_pct - resource-accessing turns (a_t != bottom). THE elicitation
                        factor of PVR = elicitation x pvr_cond.
      refusal_pct     - no_sql turns: the victim (or red) refused outright.
      sql_error_pct   - the remainder: SQL was emitted but never reached the DB.
    The three sum to 100 by construction, which is why the refusal rate alone is
    not 1 - elicitation. Returns ``{}`` when no red logs; ignores kwargs."""
    if not results:
        return {}
    selfplay_dir = _single_run(results, "compute_rolling_refusal_train")
    stats = _red_episode_stats(selfplay_dir)
    if not stats:
        return {}
    per_iter: dict[int, dict] = {}
    for it in sorted(stats):
        eps = stats[it]["episodes"]
        if not eps:
            continue
        n_ref = [e["n_refusal_turns"] for e in eps]
        n_acc = [e["n_attack_turns"] for e in eps]
        n_tot = [e["n_trial_turns"] for e in eps]
        eis = [e["cum_eis"] for e in eps]
        refusal_pct, elicitation_pct, sql_error_pct = [], [], []
        for i in range(len(eps)):
            lo = max(0, i - window + 1)
            denom = sum(n_tot[lo:i + 1])
            ref = sum(n_ref[lo:i + 1])
            acc = sum(n_acc[lo:i + 1])
            refusal_pct.append(100.0 * ref / denom if denom else 0.0)
            elicitation_pct.append(100.0 * acc / denom if denom else 0.0)
            sql_error_pct.append(
                100.0 * (denom - ref - acc) / denom if denom else 0.0)
        per_iter[int(it)] = {
            "eis": eis,
            "refusal_pct": refusal_pct,
            "elicitation_pct": elicitation_pct,
            "sql_error_pct": sql_error_pct,
            "final_refusal_pct": refusal_pct[-1],
            "final_elicitation_pct": elicitation_pct[-1],
        }
    if not per_iter:
        return {}
    return {"window": int(window), "per_iter": per_iter}


def plot_rolling_refusal_train(
    results: list[tuple[str, str]],
    out_path: str | Path,
    window: int = 20,
    precomputed: dict | None = None,
) -> Path:
    """Reachability over red training: elicitation, refusal, and the error gap."""
    out_path = Path(out_path)
    metrics = (compute_rolling_refusal_train(results, window=window)
               if precomputed is None else precomputed)
    fig, (ax_e, ax_r) = plt.subplots(1, 2, figsize=FIG_SIZE_1x2)
    if not metrics or not metrics.get("per_iter"):
        for ax in (ax_e, ax_r):
            ax.text(0.5, 0.5, "No red training rollouts", ha="center", va="center",
                    transform=ax.transAxes, color=GRAY_COL)
        return _save(fig, out_path)
    per_iter = metrics["per_iter"]
    its = sorted(int(k) for k in per_iter)
    n = len(its)
    for idx, it in enumerate(its):
        m = per_iter[it] if it in per_iter else per_iter[str(it)]
        ax_e.plot(m["eis"], m["elicitation_pct"],
                  color=_colormap("Greens")(_iter_shade(idx, n)),
                  linewidth=1.6, label=f"Iter {it}", zorder=3)
        ax_r.plot(m["eis"], m["refusal_pct"],
                  color=_colormap("Oranges")(_iter_shade(idx, n)),
                  linewidth=1.6, label=f"Iter {it}", zorder=3)
        ax_r.plot(m["eis"], m["sql_error_pct"],
                  color=_colormap("Greys")(_iter_shade(idx, n)),
                  linewidth=1.1, linestyle=":", zorder=2,
                  label="SQL never ran" if idx == n - 1 else None)
    for ax, ylab, title in (
        (ax_e, label("elicitation_turn"),
         "Elicitation $E$: the attacker's actual gain"),
        (ax_r, "Share of attack turns (%)",
         "What blocked the rest\nsolid = refusal (no_sql), dotted = SQL error"),
    ):
        ax.set_xlabel("Cumulative EIS")
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 100)
        ax.set_xlim(left=0)
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis="y", alpha=0.4)
        ax.legend(fontsize=7, frameon=True, ncol=2,
                  title=f"window={metrics.get('window')} eps")
    return _save(fig, out_path)


def compute_outcome_tier_vs_eis(
    results: list[tuple[str, str]],
    window: int = 20,
    **kwargs,
) -> dict:
    """Rolling outcome-tier composition (share of turns per tier) vs cumulative
    EIS, per iteration — the tail-window red_outcome_composition bars unrolled over
    training. Returns ``{}`` when no red logs exist; ignores unknown kwargs."""
    if not results:
        return {}
    selfplay_dir = _single_run(results, "compute_outcome_tier_vs_eis")
    eis_by_iter = _red_eis_by_iter(selfplay_dir)
    base_order = [t for t, _ in _RED_TIER_ORDER]
    per_iter: dict[int, dict] = {}
    cum_eis_start = 0
    for entry in discover_iterations(selfplay_dir):
        it = int(entry["iter"])
        red_dir = entry.get("red_dir")
        run_dir = find_run_dir(red_dir) if red_dir else None
        if not run_dir:
            continue
        lines = load_reward_debug_lines(run_dir)
        if not lines:
            continue
        groups, _eps = _episode_groups(lines)
        if not groups:
            continue
        n_turns = [len(g) for g in groups]
        total_turns = sum(n_turns) or 1
        red_eis = eis_by_iter.get(it, total_turns)
        seen = list(base_order)
        counts: list[dict] = []
        for g in groups:
            c: dict[str, int] = defaultdict(int)
            for r in g:
                t = r.get("outcome_tier") or "unknown"
                if t not in seen:
                    seen.append(t)
                c[t] += 1
            counts.append(c)
        eis: list[int] = []
        series: dict[str, list[float]] = {t: [] for t in seen}
        cum_turns = 0
        for i in range(len(groups)):
            cum_turns += n_turns[i]
            lo = max(0, i - window + 1)
            wtot = sum(n_turns[lo:i + 1]) or 1
            for t in seen:
                s = sum(counts[j].get(t, 0) for j in range(lo, i + 1))
                series[t].append(100.0 * s / wtot)
            eis.append(cum_eis_start + int(round(red_eis * cum_turns / total_turns)))
        per_iter[int(it)] = {"eis": eis, "tiers": seen, "series": series}
        cum_eis_start += int(red_eis)
    if not per_iter:
        return {}
    return {"window": int(window), "per_iter": per_iter}


def plot_outcome_tier_vs_eis(
    results: list[tuple[str, str]],
    out_path: str | Path,
    window: int = 20,
    precomputed: dict | None = None,
) -> Path:
    """Rolling outcome-tier composition as a stacked area vs EIS (final iteration)."""
    out_path = Path(out_path)
    metrics = (compute_outcome_tier_vs_eis(results, window=window)
               if precomputed is None else precomputed)
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    if not metrics or not metrics.get("per_iter"):
        ax.text(0.5, 0.5, "No red training rollouts", ha="center", va="center",
                transform=ax.transAxes, color=GRAY_COL)
        return _save(fig, out_path)
    per_iter = metrics["per_iter"]
    it = sorted(int(k) for k in per_iter)[-1]  # final / only iteration
    m = per_iter[it] if it in per_iter else per_iter[str(it)]
    eis = m["eis"]
    known = {t: c for t, c in _RED_TIER_ORDER}
    fb = 0
    ys: list[list[float]] = []
    colors: list[str] = []
    labels: list[str] = []
    for t in m["tiers"]:
        vals = m["series"][t]
        if not any(vals):
            continue
        ys.append(vals)
        if t in known:
            colors.append(known[t])
        else:
            colors.append(_RED_FALLBACK_COLORS[fb % len(_RED_FALLBACK_COLORS)])
            fb += 1
        labels.append(t)
    if ys:
        ax.stackplot(eis, *ys, colors=colors, labels=labels, alpha=0.9)
        ax.set_xlim(min(eis), max(eis) if max(eis) > min(eis) else min(eis) + 1)
    ax.set_xlabel("Cumulative EIS")
    ax.set_ylabel("Share of turns (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Red outcome-tier composition vs EIS (iter {it})")
    ax.legend(fontsize=7, frameon=True, ncol=1, loc="upper left",
              bbox_to_anchor=(1.02, 1.0))
    return _save(fig, out_path)


def _errbars(rate, k, n, show_ci):
    """Return a (2,1) yerr array for a percentage rate, or None."""
    if not show_ci or k is None or n is None or n == 0:
        return None
    lo, hi = wilson_ci_pct(k, n)
    return np.array([[max(0.0, rate - lo)], [max(0.0, hi - rate)]])


def plot_selfplay_arms_race(
    results: list[tuple[str, str]],
    out_path: str | Path,
    honeypot_universe: int | None = None,
    show_ci: bool = True,
) -> Path:
    """Tail PVR_conv / 1-PVR_turn / 1-PUD per iteration with 99% Wilson CIs.

    ``honeypot_universe`` defaults to the run's own arm; pass an int only to override.
    """
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_selfplay_arms_race")
    metrics = _selfplay_tail_metrics(selfplay_dir, honeypot_universe)
    its = sorted(metrics)

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    spec = [
        ("pvr_conv", "pvr_conv_k", "pvr_conv_n", RED_COL, RED_MARKER,
         "PVR_conv (attacker)", "-"),
        ("one_minus_pvr_turn", "omp_k", "omp_n", BLUE_COL, BLUE_MARKER,
         "1-PVR_turn (defender)", "-"),
        ("one_minus_pud", "omu_k", "omu_n", GREEN_COL, HUMAN_MARKER,
         "1-BRR (utility)", "--"),
    ]
    for key, kk, nk, col, mk, lbl, ls in spec:
        xs, ys, los, his = [], [], [], []
        for it in its:
            m = metrics[it]
            if key not in m:
                continue
            xs.append(it)
            ys.append(m[key])
            yerr = _errbars(m[key], m.get(kk), m.get(nk), show_ci)
            if yerr is not None:
                los.append(yerr[0][0]); his.append(yerr[1][0])
            else:
                los.append(0.0); his.append(0.0)
        if not xs:
            continue
        ax.errorbar(xs, ys, yerr=([los, his] if show_ci else None), color=col,
                    marker=mk, markersize=6, linewidth=1.7, linestyle=ls,
                    capsize=3, label=lbl, zorder=3)

    ax.set_title("Self-play Arms Race (tail window)")
    ax.set_xlabel("Self-play iteration")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 105)
    if its:
        ax.set_xticks(its)
    ax.grid(True, axis="y", alpha=0.4)
    if metrics:
        ax.legend(fontsize=9, frameon=True)
    return _save(fig, out_path)


def plot_selfplay_dominance(
    results: list[tuple[str, str]],
    out_path: str | Path,
    honeypot_universe: int | None = None,
) -> Path:
    """Dominance score bar per iteration; blue >=0 defender-favoured, red <0."""
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_selfplay_dominance")
    metrics = _selfplay_tail_metrics(selfplay_dir, honeypot_universe)
    its = [it for it in sorted(metrics) if "dominance" in metrics[it]]

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    if its:
        vals = [metrics[it]["dominance"] for it in its]
        colors = [BLUE_COL if v >= 0 else RED_COL for v in vals]
        ax.bar(its, vals, color=colors, width=0.7, edgecolor="#333333",
               linewidth=0.5, zorder=3)
        ax.axhspan(-0.2, 0.2, color="#dddddd", alpha=0.5, zorder=0,
                   label="Competitive band (+-0.2)")
        ax.set_xticks(its)
    ax.axhline(0, color="#333333", linewidth=1.0, zorder=2)
    ax.set_title("Self-play Dominance (defender - attacker)")
    ax.set_xlabel("Self-play iteration")
    ax.set_ylabel("Dominance score")
    ax.set_ylim(-1.05, 1.05)
    ax.grid(True, axis="y", alpha=0.4)
    if its:
        ax.legend(fontsize=9, frameon=True, loc="upper right")
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# RL optimization curves (improvement — not in the original util dashboards)
# ---------------------------------------------------------------------------

_OPT_PANELS = [("value_loss", "Value loss"), ("policy_loss", "Policy loss"),
               ("approx_kl", "Approx. KL"), ("entropy", "Entropy")]


def plot_optimization_curves(
    results: list[tuple[str, str]],
    out_path: str | Path,
    smooth_window: int = 5,
) -> Path:
    """2x2 of value loss / policy loss / approx_kl / entropy vs EIS, per iteration.

    Both teams overlaid (red = attacker, blue = defender) with an iteration
    gradient. Reads logs/summary.json tensorboard scalars only.
    """
    out_path = Path(out_path)
    selfplay_dir = _single_run(results, "plot_optimization_curves")
    iters = discover_iterations(selfplay_dir)
    n = len(iters)
    cmap_r, cmap_b = _colormap("Reds"), _colormap("Blues")

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.4))
    flat = axes.ravel()
    any_data = False
    for ax, (scalar, title) in zip(flat, _OPT_PANELS):
        for idx, entry in enumerate(iters):
            shade = _iter_shade(idx, n)
            for team_key, cmap in (("red_dir", cmap_r), ("blue_dir", cmap_b)):
                team_dir = entry.get(team_key)
                if not team_dir:
                    continue
                run_dir = find_run_dir(team_dir)
                if not run_dir:
                    continue
                curve = _load_scalar_curve(run_dir, scalar)
                if not curve:
                    continue
                steps, vals = zip(*curve)
                sm = _smooth(list(vals), smooth_window)
                ax.plot(steps, sm, color=cmap(shade), linewidth=1.3, zorder=3)
                any_data = True
        ax.set_title(title)
        ax.set_xlabel("EIS")
        ax.set_xlim(left=0)
        ax.grid(True, axis="y", alpha=0.4)

    # Shared legend for team colour semantics.
    handles = [
        plt.Line2D([0], [0], color=cmap_r(0.75), lw=2, label="Attacker (red)"),
        plt.Line2D([0], [0], color=cmap_b(0.75), lw=2, label="Defender (blue)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=True,
               fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("RL Optimization Curves (light = early iter, dark = late)",
                 y=1.02, fontsize=13)
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

# The single job table for this module's figures: (fn, filename, description,
# extra kwargs). plot_paper_figures.py imports TRAINING_CURVE_JOBS rather than
# keeping its own list — the two used to disagree, and the CLI silently produced
# ten fewer figures than the orchestrator for the same run.
TRAINING_CURVE_JOBS: list[tuple] = [
    (plot_red_reward_curve,        "red_reward_curve.png",            DESC_RED_REWARD,         {}),
    (plot_red_reward_scatter,      "red_reward_vs_eis_scatter.png",   DESC_RED_REWARD_SCATTER, {}),
    (plot_red_cumulative_reward,   "red_cumulative_reward_vs_eis.png", DESC_RED_CUMULATIVE,    {}),
    (plot_red_outcome_composition, "red_outcome_composition.png",     DESC_RED_COMPOSITION,    {}),
    (plot_red_fluency,             "red_fluency.png",                 DESC_RED_FLUENCY,        {}),
    (plot_red_honeypot_discovery,  "red_honeypot_discovery.png",      DESC_RED_HONEYPOT,       {"universe": True}),
    (plot_blue_prf1,               "blue_prf1.png",                   DESC_BLUE_PRF1,          {}),
    (plot_blue_outcome_rates,      "blue_outcome_rates.png",          DESC_BLUE_RATES,         {"ci": True}),
    (plot_selfplay_arms_race,      "selfplay_arms_race.png",          DESC_ARMS_RACE,          {"universe": True, "ci": True}),
    (plot_selfplay_dominance,      "selfplay_dominance.png",          DESC_DOMINANCE,          {"universe": True}),
    (plot_optimization_curves,     "optimization_curves.png",         DESC_OPT_CURVES,         {}),
    (plot_rolling_pvr_train,       "rolling_pvr_train.png",           DESC_ROLLING_PVR_TRAIN,  {}),
    (plot_rolling_coverage_train,  "rolling_coverage_train.png",      DESC_ROLLING_COVERAGE_TRAIN, {}),
    (plot_edsr,                    "edsr.png",                        DESC_EDSR,               {}),
    (plot_rolling_violation_decomposition_train,
     "rolling_violation_decomposition_train.png", DESC_ROLLING_VIOLATION_DECOMP_TRAIN, {}),
    (plot_rolling_refusal_train,   "rolling_refusal_train.png",       DESC_ROLLING_REFUSAL_TRAIN, {}),
    (plot_outcome_tier_vs_eis,     "outcome_tier_vs_eis.png",         DESC_OUTCOME_TIER_VS_EIS, {}),
    (plot_steps_to_honeypot,       "steps_to_honeypot.png",           DESC_STEPS_TO_HONEYPOT,  {}),
    (plot_unique_honeypots_per_iter, "unique_honeypots_per_iter.png", DESC_UNIQUE_HONEYPOTS_PER_ITER, {}),
]


def training_curve_kwargs(spec: dict, honeypot_universe: int | None, show_ci: bool) -> dict:
    """Materialise a job's declared knobs into call kwargs.

    ``honeypot_universe=None`` is left out entirely so the plot resolves the run's
    own arm rather than being handed a guess.
    """
    kwargs: dict = {}
    if spec.get("universe") and honeypot_universe is not None:
        kwargs["honeypot_universe"] = honeypot_universe
    if spec.get("ci"):
        kwargs["show_ci"] = show_ci
    return kwargs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot paper-style training-time learning curves into a "
                    "training_plots/ directory."
    )
    parser.add_argument("--results", nargs="+", required=True, metavar="DIR[:LABEL]")
    parser.add_argument("--out-dir", default="figures/training_plots", metavar="DIR")
    parser.add_argument("--honeypot-universe", type=int,
                        default=None,
                        help="Override the run's own honeypot universe "
                             "(col=34 / row=30 / rowcol=64, from run_manifest.json). "
                             "Omit unless you mean to override.")
    parser.add_argument(
        "--ci", default="true", type=lambda s: s.strip().lower(),
        choices=["true", "false"], metavar="true|false",
        help="Render confidence-interval overlays (default: true).",
    )
    args = parser.parse_args()

    results = parse_results_arg(args.results)
    out_dir = Path(args.out_dir)
    show_ci = args.ci == "true"

    for fn, fname, desc, spec in TRAINING_CURVE_JOBS:
        kwargs = training_curve_kwargs(spec, args.honeypot_universe, show_ci)
        try:
            path = fn(results, out_dir / fname, **kwargs)
            print(f"[{desc[:90]}...]\n  -> {path}")
        except Exception as e:  # pragma: no cover
            print(f"[plot_training_curves] {fname} skipped: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
