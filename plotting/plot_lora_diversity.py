"""
LoRA task-vector (ΔW = α/r · B@A) evolution across self-play iterations.

Output files:
  lora_drift.png             cumulative drift from base (‖ΔW_k‖_F)
  lora_delta.png             per-iteration change (‖ΔW_k − ΔW_{k-1}‖_F)
  lora_cosine.png            1×2: (a) consecutive cosine, (b) cosine vs iteration 1
  lora_layer_novelty_<team>  per-round DISTRIBUTION of per-layer consecutive cosine,
                             as a ridgeline faceted by q/k/v/o projection
  lora_depth_profile.png     per-layer ‖ΔW‖ over (transformer depth × round)
  lora_relative_drift.png    ΔW/‖W‖ against the negligible-shift threshold
  lora_effective_rank.png    spectral effective rank of ΔW per round
  lora_path_straightness.png ‖ΔW_k‖ / Σ‖δ_i‖ — directional learning vs wandering

All geometry comes from ``util.lora_geometry``, which contracts on the r×r Gram and
never materialises a dense ΔW. That is exact, not an approximation, and it is what
makes this runnable: for this repo's Qwen3-8B red adapter a dense ΔW is 6.04 GB in
fp32, so a 16-round red+blue sweep would otherwise need ~149 GB of RAM against the
~3 GB the factored form uses. No GPU is involved at any point.

Can be run standalone:
    python plotting/plot_lora_diversity.py --results results-<ID>
Or imported:
    from plotting.plot_lora_diversity import plot_lora_diversity, DESCRIPTION
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from ._data import (
        apply_paper_style, parse_results_arg, write_sidecar,
        RED_COL, BLUE_COL, GRAY_COL,
        FIG_SIZE_SINGLE, FIG_SIZE_1x2,
    )
except ImportError:
    # Running as a script puts plotting/ on sys.path, not the repo root. Matches the
    # bootstrap in plot_temporal_pvr.py.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from plotting._data import (
        apply_paper_style, parse_results_arg, write_sidecar,
        RED_COL, BLUE_COL, GRAY_COL,
        FIG_SIZE_SINGLE, FIG_SIZE_1x2,
    )

apply_paper_style()

DESCRIPTION = (
    "LoRA task-vector (ΔW = α/r · B@A) evolution across self-play iterations. "
    "lora_drift.png: cumulative Frobenius drift from the base model per iteration. "
    "lora_delta.png: per-iteration change ‖ΔW_k − ΔW_{k-1}‖_F. "
    "lora_cosine.png: (a) consecutive cosine similarity (novelty), "
    "(b) cosine vs. iteration 1 (strategy drift). "
    "lora_layer_novelty_<team>.png: the per-layer distribution behind panel (a), "
    "as a ridgeline over rounds faceted by projection. "
    "lora_depth_profile.png: per-layer ‖ΔW‖ over transformer depth × round. "
    "lora_relative_drift.png: ΔW/‖W‖ vs the negligible-shift threshold. "
    "lora_effective_rank.png: spectral effective rank of ΔW per round. "
    "lora_path_straightness.png: ‖ΔW_k‖ / Σ‖δ_i‖ per round."
)

# Order of the attention projections in the ridgeline facets.
MODULE_ORDER = ("q_proj", "k_proj", "v_proj", "o_proj")

# Below this ΔW/‖W‖ the adapter trained but moved too little to matter. Mirrors
# util/lora_drift_diagnostics.py --negligible-ratio.
DEFAULT_NEGLIGIBLE_RATIO = 1e-4

_TEAM_COL = {"red": RED_COL, "blue": BLUE_COL}


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def _side_metrics(adapters: dict[int, "Path"], base_norm: float | None) -> dict:
    """Every per-round series for one team, from one pass over its adapters.

    Adapters are loaded once and held as raw A/B factors (0.1 GB each), never
    expanded. Returns plain JSON-serialisable lists keyed by ``iters``.
    """
    from util import lora_geometry as G  # noqa: PLC0415

    iters = sorted(adapters)
    if not iters:
        return {}

    loaded = [G.load_lora_layers(adapters[n]) for n in iters]

    norms = [G.norm(a) for a in loaded]
    layer_n2 = [G.layer_norm2(a) for a in loaded]

    # Per-iteration change; iteration 1 is measured against the base (ΔW_0 = 0).
    delta_norm: list[float] = []
    cos_consec: list[float | None] = []
    layer_cos_consec: list[dict[str, float] | None] = []
    for i, a in enumerate(loaded):
        if i == 0:
            delta_norm.append(norms[0])
            cos_consec.append(None)
            layer_cos_consec.append(None)
        else:
            prev = loaded[i - 1]
            delta_norm.append(G.distance(a, prev))
            cos_consec.append(G.cosine(a, prev))
            layer_cos_consec.append(G.layer_cosine(a, prev))

    cos_vs1 = [1.0 if i == 0 else G.cosine(a, loaded[0]) for i, a in enumerate(loaded)]

    # Path straightness: net displacement over distance actually travelled.
    straightness: list[float] = []
    travelled = 0.0
    for i, n in enumerate(iters):
        travelled += delta_norm[i]
        straightness.append(norms[i] / travelled if travelled > 1e-12 else float("nan"))

    # Spectral effective rank, averaged over layers with quartiles for the band.
    eff_rank_mean: list[float] = []
    eff_rank_q1: list[float] = []
    eff_rank_q3: list[float] = []
    max_rank = 0
    for a in loaded:
        svals = G.singular_values(a)
        per_layer = [G.effective_rank(sv) for sv in svals.values()]
        max_rank = max(max_rank, max((len(sv) for sv in svals.values()), default=0))
        if per_layer:
            eff_rank_mean.append(float(np.mean(per_layer)))
            eff_rank_q1.append(float(np.percentile(per_layer, 25)))
            eff_rank_q3.append(float(np.percentile(per_layer, 75)))
        else:
            eff_rank_mean.append(float("nan"))
            eff_rank_q1.append(float("nan"))
            eff_rank_q3.append(float("nan"))

    # Depth profile: ‖ΔW‖ per transformer block, summed over the four projections.
    depths = sorted({d for m in layer_n2 for d in (G.layer_depth(k) for k in m) if d is not None})
    depth_profile: list[list[float]] = []
    for m in layer_n2:
        row = []
        for d in depths:
            tot = sum(v for k, v in m.items() if G.layer_depth(k) == d)
            row.append(math.sqrt(max(tot, 0.0)))
        depth_profile.append(row)

    # Ridgeline payload: per-layer consecutive cosine, bucketed by projection.
    novelty_by_module: dict[str, list[list[float]]] = {m: [] for m in MODULE_ORDER}
    for lc in layer_cos_consec:
        for mod in MODULE_ORDER:
            novelty_by_module[mod].append(
                [] if lc is None else [v for k, v in lc.items() if G.layer_module(k) == mod]
            )

    rel_drift = [n / base_norm for n in norms] if base_norm else None

    return {
        "iters": iters,
        "norm": norms,
        "delta_norm": delta_norm,
        "cos_consec": cos_consec,
        "cos_vs1": cos_vs1,
        "straightness": straightness,
        "eff_rank_mean": eff_rank_mean,
        "eff_rank_q1": eff_rank_q1,
        "eff_rank_q3": eff_rank_q3,
        "max_rank": max_rank,
        "depths": depths,
        "depth_profile": depth_profile,
        "novelty_by_module": novelty_by_module,
        "base_norm": base_norm,
        "rel_drift": rel_drift,
        "n_layers": len(layer_n2[0]) if layer_n2 else 0,
    }


def compute_lora_metrics(
    red_adapters: dict[int, "Path"],
    blue_adapters: dict[int, "Path"],
    red_base_norm: float | None = None,
    blue_base_norm: float | None = None,
) -> dict:
    """Per-iteration LoRA task-vector metrics for both teams.

    The legacy flat keys (``red_iters``, ``red_norm``, ``red_delta_norm``,
    ``red_cos_consec``, ``red_cos_vs1`` and the blue equivalents, plus
    ``shared_iters``) are preserved so previously cached
    ``lora_delta_metrics.json`` files stay readable. The richer per-team payload
    lives under ``red`` / ``blue``.

    ``rb_cosine`` is intentionally absent — see ``plot_lora_cosine``.
    """
    red = _side_metrics(red_adapters, red_base_norm)
    blue = _side_metrics(blue_adapters, blue_base_norm)

    out: dict = {"red": red, "blue": blue}
    for name, m in (("red", red), ("blue", blue)):
        out[f"{name}_iters"] = m.get("iters", [])
        out[f"{name}_norm"] = m.get("norm", [])
        out[f"{name}_delta_norm"] = m.get("delta_norm", [])
        out[f"{name}_cos_consec"] = m.get("cos_consec", [])
        out[f"{name}_cos_vs1"] = m.get("cos_vs1", [])
    out["shared_iters"] = sorted(set(out["red_iters"]) & set(out["blue_iters"]))
    return out


# ---------------------------------------------------------------------------
# Discovery / validation
# ---------------------------------------------------------------------------

def _resolve_adapters(
    selfplay_dir: str,
    expected_iters: int | None,
) -> tuple[dict[int, Path], dict[int, Path]]:
    """Discover the final adapter per iteration per side, and check coverage.

    Base models are validated PER TEAM. Red and blue are deliberately allowed to
    differ (this repo runs red=Qwen3-8B against blue=Arctic-Text2SQL-R1-7B); only a
    team that disagrees with itself is an error.
    """
    from util import lora_geometry as G  # noqa: PLC0415

    red, blue = G.discover_final_adapters(selfplay_dir)

    for team, adapters in (("red", red), ("blue", blue)):
        bases = {G.read_base_model(p) for p in adapters.values()}
        if len(bases) > 1:
            raise RuntimeError(
                f"{selfplay_dir}: {team} adapters disagree on base model: {sorted(bases)}"
            )

    if expected_iters is not None:
        short = []
        if len(red) < expected_iters:
            short.append(f"red={len(red)}/{expected_iters}")
        if len(blue) < expected_iters:
            short.append(f"blue={len(blue)}/{expected_iters}")
        if short:
            raise RuntimeError(
                f"[plot_lora_diversity] {selfplay_dir}: expected {expected_iters} iters "
                f"but got {', '.join(short)}. Use --expected-iters to match actual run "
                f"length, or check that iter_* checkpoints are present."
            )
    return red, blue


def _base_norms(
    red: dict[int, Path],
    blue: dict[int, Path],
    red_dir: str | None,
    blue_dir: str | None,
) -> tuple[float | None, float | None]:
    """‖W‖_F over the targeted projections, per team. None when unresolvable."""
    from util import lora_geometry as G  # noqa: PLC0415

    def one(adapters: dict[int, Path], explicit: str | None) -> float | None:
        if not adapters:
            return None
        got = G.resolve_base_norm(
            adapters[min(adapters)], G.DEFAULT_TARGETS, explicit,
            note_fn=lambda m: print(f"  [plot_lora_diversity] {m}", file=sys.stderr),
        )
        return got[0] if got else None

    return one(red, red_dir), one(blue, blue_dir)


def compute_lora(
    results: list[tuple[str, str]],
    base_model: str | None = None,
    **kwargs,
) -> dict:
    """Pure compute export of the LoRA task-vector metrics for a single run.

    Resolution order (no matplotlib / no file writes):
      1. The precomputed cache ``<selfplay_dir>/lora_delta/lora_delta_metrics.json``.
      2. Otherwise recompute via ``compute_lora_metrics``.

    This is the SAME resolution ``plot_lora_diversity`` uses — the two used to be
    separate paths that disagreed about the cache and about base-model validation.

    Returns ``{}`` when no run is available or no valid checkpoints exist.
    """
    if not results:
        return {}
    selfplay_dir = results[0][1]

    cached = load_cached_metrics(selfplay_dir)
    if cached is not None:
        return cached

    try:
        red, blue = _resolve_adapters(selfplay_dir, None)
        if not red and not blue:
            return {}
        rn, bn = _base_norms(red, blue, None, None)
        metrics = compute_lora_metrics(red, blue, rn, bn)
    except (ImportError, ModuleNotFoundError):
        return {}
    except Exception as e:  # pragma: no cover - defensive; never crash the exporter
        print(f"  [compute_lora] recompute failed: {e}", file=sys.stderr)
        return {}
    return {**metrics, "source": "recomputed"}


def load_cached_metrics(selfplay_dir: str | Path) -> dict | None:
    """Return the cached metrics dict, or None when there is no usable cache."""
    cache = Path(selfplay_dir) / "lora_delta" / "lora_delta_metrics.json"
    if not cache.is_file():
        return None
    try:
        data = json.load(open(cache))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    return {**data, "source": "lora_delta_metrics.json"}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _series(ax, m: dict, team: str, key: str, label: str) -> bool:
    """Plot one team's per-round series. False when the team has no data."""
    side = m.get(team) or {}
    iters, vals = side.get("iters"), side.get(key)
    if not iters or not vals:
        return False
    ax.plot(iters, vals, color=_TEAM_COL[team], marker="o" if team == "red" else "s",
            lw=2.0, label=label, linestyle="-" if team == "red" else "--")
    return True


def _finish(ax, title: str, ylabel: str, iters: list[int]) -> None:
    ax.set_title(title)
    ax.set_xlabel("Self-play round $k$")
    ax.set_ylabel(ylabel)
    if iters:
        ax.set_xticks(iters)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(True, alpha=0.3)


def _all_iters(m: dict) -> list[int]:
    return sorted({*(m.get("red") or {}).get("iters", []),
                   *(m.get("blue") or {}).get("iters", [])})


def _save(fig, out_path: Path, has_suptitle: bool = False) -> Path:
    # tight_layout does not reserve room for a suptitle, so a figure that has one
    # gets its top strip back explicitly or the title lands on the first row of
    # panel titles.
    rect = (0.0, 0.0, 1.0, 0.96) if has_suptitle else None
    fig.tight_layout(pad=0.4, rect=rect)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Plot saved: {out_path}")
    return out_path


def plot_lora_drift(m: dict, out_path: Path) -> Path:
    """Cumulative drift ‖ΔW_k‖_F from the base model."""
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    _series(ax, m, "red", "norm", "Red team")
    _series(ax, m, "blue", "norm", "Blue team")
    _finish(ax, "Cumulative drift from base model", r"$\|\Delta W_k\|_F$", _all_iters(m))
    return _save(fig, out_path)


def plot_lora_delta(m: dict, out_path: Path) -> Path:
    """Per-iteration change ‖ΔW_k − ΔW_{k-1}‖_F."""
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    _series(ax, m, "red", "delta_norm", "Red team")
    _series(ax, m, "blue", "delta_norm", "Blue team")
    _finish(ax, r"Per-round change $\|\Delta W_k - \Delta W_{k-1}\|_F$",
            r"$\|\Delta W_k - \Delta W_{k-1}\|_F$", _all_iters(m))
    return _save(fig, out_path)


def plot_lora_cosine(m: dict, out_path: Path) -> Path:
    """1×2 cosine panel: novelty per step, and drift from the seed policy.

    A third panel used to show red-vs-blue cosine. It is commented out rather than
    deleted: with red on Qwen3-8B (36 layers, 4096-d) and blue on
    Arctic-Text2SQL-R1-7B (28 layers, 3584-d) the two ΔW live in different weight
    spaces, so the inner product is undefined — layer names collide while shapes do
    not. Restore it only for a run where both teams share a base model, and read
    the deleted plot_lora_orthogonality.py (commit 33069c5) first: even then the
    null expectation is ~0, so a near-zero value carries no information by itself.
    """
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE_1x2)
    iters = _all_iters(m)

    for team, label in (("red", "Red team"), ("blue", "Blue team")):
        side = m.get(team) or {}
        it, cc = side.get("iters"), side.get("cos_consec")
        if it and cc:
            xs = [n for n, v in zip(it, cc) if v is not None]
            ys = [v for v in cc if v is not None]
            if xs:
                axes[0].plot(xs, ys, color=_TEAM_COL[team],
                             marker="o" if team == "red" else "s", lw=2.0,
                             label=label, linestyle="-" if team == "red" else "--")

    _series(axes[1], m, "red", "cos_vs1", "Red team")
    _series(axes[1], m, "blue", "cos_vs1", "Blue team")

    _finish(axes[0], "Consecutive cosine similarity\n(novelty per round)",
            r"$\cos(\Delta W_k,\,\Delta W_{k-1})$", iters)
    _finish(axes[1], "Cosine vs. round 1\n(strategy drift from seed)",
            r"$\cos(\Delta W_k,\,\Delta W_1)$", iters)
    for ax in axes:
        ax.set_ylim(-1.05, 1.05)
        ax.axhline(0, color=GRAY_COL, lw=1.0, ls="--", alpha=0.5)

    # --- (c) Red-blue cosine similarity (arms-race alignment) -------------------
    # Undefined across heterogeneous base models; see the docstring above.
    # ax = axes[2]
    # shared = m["shared_iters"]
    # if shared:
    #     ax.plot(shared, m["rb_cosine"], color=GRAY_COL, marker="D", lw=2.0,
    #             label="Red vs. Blue")
    # _finish(ax, "Red-Blue cosine similarity\n(arms-race alignment)",
    #         r"$\cos(\Delta W^{\rm red}_k,\,\Delta W^{\rm blue}_k)$", iters)

    return _save(fig, out_path)


def plot_lora_layer_novelty(m: dict, team: str, out_path: Path) -> Path | None:
    """Ridgeline of the per-layer consecutive-cosine DISTRIBUTION, per round.

    ``lora_cosine`` panel (a) plots the mean of these values. The mean can sit flat
    across rounds while the distribution splits, so this is the figure that actually
    tests whether novelty is uniform across the network.

    Round 1 is absent by construction: consecutive cosine needs a predecessor.
    """
    side = m.get(team) or {}
    by_mod = side.get("novelty_by_module") or {}
    iters = side.get("iters") or []
    if not iters or not by_mod:
        return None

    # Rounds with a predecessor, newest at the top.
    rows = [(i, n) for i, n in enumerate(iters) if i > 0]
    if not rows:
        return None

    mods = [mm for mm in MODULE_ORDER if any(by_mod.get(mm, [])[i] for i, _ in rows)]
    if not mods:
        return None

    colour = _TEAM_COL[team]
    fig, axes = plt.subplots(
        1, len(mods), figsize=(3.4 * len(mods), 0.42 * len(rows) + 2.0),
        sharex=True, sharey=True, squeeze=False,
    )

    # One shared support so every ridge is directly comparable.
    allv = [v for mm in mods for i, _ in rows for v in by_mod[mm][i]]
    lo, hi = (min(allv), max(allv)) if allv else (-1.0, 1.0)
    pad = max(0.02, 0.08 * (hi - lo))
    grid = np.linspace(lo - pad, hi + pad, 256)
    spacing = 1.0

    for ax_i, mod in enumerate(mods):
        ax = axes[0][ax_i]
        for row_i, (i, n) in enumerate(rows):
            vals = np.asarray(by_mod[mod][i], dtype=float)
            base = row_i * spacing
            ax.axhline(base, color=GRAY_COL, lw=0.4, alpha=0.35, zorder=1)
            if vals.size < 2 or np.ptp(vals) < 1e-12:
                if vals.size:
                    ax.plot([vals[0], vals[0]], [base, base + 0.7 * spacing],
                            color=colour, lw=1.4, zorder=3)
                continue
            dens = _kde(vals, grid)
            dens = dens / dens.max() * 0.9 * spacing
            ax.fill_between(grid, base, base + dens, color=colour,
                            alpha=0.55, lw=0.0, zorder=2 + row_i * 0.001)
            ax.plot(grid, base + dens, color="white", lw=0.7,
                    zorder=2 + row_i * 0.001)
        ax.set_title(mod, fontsize=11)
        ax.set_xlabel(r"$\cos(\Delta W_k^{(\ell)},\,\Delta W_{k-1}^{(\ell)})$")
        ax.grid(False)
        ax.spines["left"].set_visible(False)

    ax0 = axes[0][0]
    ax0.set_yticks([r * spacing for r in range(len(rows))])
    ax0.set_yticklabels([f"r{n}" for _, n in rows], fontsize=8)
    ax0.set_ylabel("Self-play round $k$")
    ax0.set_ylim(-0.3 * spacing, (len(rows) - 1) * spacing + 1.1 * spacing)

    n_layers = len(by_mod[mods[0]][rows[0][0]])
    fig.suptitle(
        f"{team.capitalize()} team — per-layer novelty distribution by round "
        f"({n_layers} layers per projection)",
        fontsize=12,
    )
    return _save(fig, out_path, has_suptitle=True)


def _kde(vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Gaussian KDE with Silverman bandwidth, floored so ties stay renderable."""
    n = vals.size
    sd = float(np.std(vals))
    iqr = float(np.subtract(*np.percentile(vals, [75, 25])))
    spread = min(sd, iqr / 1.349) if iqr > 0 else sd
    bw = 0.9 * spread * n ** (-0.2)
    bw = max(bw, 1e-3 * max(1.0, float(np.ptp(grid))))
    z = (grid[None, :] - vals[:, None]) / bw
    return np.exp(-0.5 * z * z).sum(axis=0) / (n * bw * math.sqrt(2 * math.pi))


def plot_lora_depth_profile(m: dict, out_path: Path) -> Path | None:
    """Per-layer ‖ΔW‖ over (transformer depth × round), normalised within round.

    Normalising each round to its own max answers 'where in the network does the
    update land', independently of how large that round's update was overall —
    which is what lora_drift already shows.
    """
    teams = [t for t in ("red", "blue") if (m.get(t) or {}).get("depth_profile")]
    if not teams:
        return None

    fig, axes = plt.subplots(1, len(teams), figsize=(6.0 * len(teams), 4.6), squeeze=False)
    for ax_i, team in enumerate(teams):
        side = m[team]
        ax = axes[0][ax_i]
        mat = np.asarray(side["depth_profile"], dtype=float)   # (rounds, depths)
        rowmax = mat.max(axis=1, keepdims=True)
        norm = np.divide(mat, rowmax, out=np.zeros_like(mat), where=rowmax > 1e-12)
        # Stretch the colour range over the values that actually occur. Normalising
        # by the round max means nothing ever lands near 0, so a fixed 0-1 scale
        # would spend most of the colormap on empty range and flatten the structure.
        lo = float(np.nanmin(norm))
        im = ax.imshow(norm.T, aspect="auto", origin="lower", cmap="magma",
                       vmin=lo, vmax=1.0,
                       extent=(side["iters"][0] - 0.5, side["iters"][-1] + 0.5,
                               side["depths"][0] - 0.5, side["depths"][-1] + 0.5))
        ax.set_title(f"{team.capitalize()} team ({len(side['depths'])} blocks)")
        ax.set_xlabel("Self-play round $k$")
        ax.set_ylabel("Transformer block (depth)")
        ax.set_xticks(side["iters"])
        ax.grid(False)
        fig.colorbar(im, ax=ax, label=r"$\|\Delta W\|_F$ / round max")
    fig.suptitle("Where the adaptation lands: per-block drift by round", fontsize=12)
    return _save(fig, out_path, has_suptitle=True)


def plot_lora_relative_drift(m: dict, out_path: Path,
                             negligible_ratio: float = DEFAULT_NEGLIGIBLE_RATIO) -> Path | None:
    """ΔW/‖W‖ per round against the negligible-shift threshold.

    ‖W‖ is the Frobenius norm of the base model's q/k/v/o projections, so this is the
    interpretable magnitude: how far the policy moved relative to what it started as.
    """
    if not any((m.get(t) or {}).get("rel_drift") for t in ("red", "blue")):
        return None

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    drew = False
    for team, label in (("red", "Red team"), ("blue", "Blue team")):
        side = m.get(team) or {}
        if side.get("rel_drift"):
            drew |= _series(ax, m, team, "rel_drift", label)
    if not drew:
        plt.close(fig)
        return None

    ax.axhline(negligible_ratio, color=GRAY_COL, lw=1.2, ls=":",
               label=f"negligible-shift threshold ({negligible_ratio:.0e})")
    ax.set_yscale("log")
    _finish(ax, "Relative drift from base model",
            r"$\|\Delta W_k\|_F\ /\ \|W\|_F$", _all_iters(m))
    return _save(fig, out_path)


def plot_lora_effective_rank(m: dict, out_path: Path) -> Path | None:
    """Spectral effective rank of ΔW per round (mean over layers, IQR band).

    exp(H) of the normalised singular-value spectrum: equal to r for a flat spectrum,
    1 for a rank-1 collapse. A fall over rounds is weight-space mode collapse.
    """
    if not any((m.get(t) or {}).get("eff_rank_mean") for t in ("red", "blue")):
        return None

    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    max_rank = 0
    for team, label in (("red", "Red team"), ("blue", "Blue team")):
        side = m.get(team) or {}
        if not side.get("eff_rank_mean"):
            continue
        _series(ax, m, team, "eff_rank_mean", label)
        ax.fill_between(side["iters"], side["eff_rank_q1"], side["eff_rank_q3"],
                        color=_TEAM_COL[team], alpha=0.15, lw=0.0)
        max_rank = max(max_rank, side.get("max_rank", 0))
    if max_rank:
        ax.axhline(max_rank, color=GRAY_COL, lw=1.2, ls=":",
                   label=f"LoRA rank $r={max_rank}$ (flat spectrum)")
    _finish(ax, "Spectral effective rank of $\\Delta W$\n(mean over layers, IQR band)",
            r"$\exp(H)$ of the $\Delta W$ spectrum", _all_iters(m))
    return _save(fig, out_path)


def plot_lora_path_straightness(m: dict, out_path: Path) -> Path | None:
    """‖ΔW_k‖ / Σ_i‖δ_i‖ — net displacement over distance actually travelled.

    1.0 means every round pushed in the same direction; values well below 1 mean
    successive rounds partly cancelled, i.e. the policy wandered rather than
    advancing.
    """
    if not any((m.get(t) or {}).get("straightness") for t in ("red", "blue")):
        return None
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
    _series(ax, m, "red", "straightness", "Red team")
    _series(ax, m, "blue", "straightness", "Blue team")
    ax.axhline(1.0, color=GRAY_COL, lw=1.2, ls=":", label="perfectly directional")
    ax.set_ylim(0.0, 1.05)
    _finish(ax, "Path straightness\n(net displacement / distance travelled)",
            r"$\|\Delta W_k\|_F\ /\ \sum_i \|\delta_i\|_F$", _all_iters(m))
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------

def plot_lora_diversity(
    results: list[tuple[str, str]],
    out_dir: str | Path,
    base_model: str | None = None,
    expected_iters: int | None = None,
    base_model_dir_red: str | None = None,
    base_model_dir_blue: str | None = None,
    negligible_ratio: float = DEFAULT_NEGLIGIBLE_RATIO,
) -> list[Path]:
    """Compute LoRA metrics for the first run and write every LoRA figure.

    Args:
        results:             [(label, selfplay_dir), ...]; only the first is used.
        out_dir:             Destination directory.
        base_model:          Optional expected base-model id, checked per team.
        expected_iters:      Fail loudly when either side has fewer valid adapters.
        base_model_dir_red:  On-disk base model for the red ΔW/‖W‖ denominator.
        base_model_dir_blue: Likewise for blue.
        negligible_ratio:    Reference line on lora_relative_drift.png.

    Returns the list of paths written (figures with no data are skipped).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not results:
        return []

    label, selfplay_dir = results[0]
    if len(results) > 1:
        print(f"  [plot_lora_diversity] {len(results)} runs given; using {label!r} only "
              f"(task vectors are not comparable across runs).", file=sys.stderr)

    red, blue = _resolve_adapters(selfplay_dir, expected_iters)
    if not red and not blue:
        print(f"  [plot_lora_diversity] No valid adapters found in {selfplay_dir}",
              file=sys.stderr)
        return []

    if base_model is not None:
        from util import lora_geometry as G  # noqa: PLC0415
        detected = {G.read_base_model(p) for p in (*red.values(), *blue.values())}
        if base_model not in detected:
            raise RuntimeError(
                f"--base-model {base_model!r} not among adapter values {sorted(detected)}"
            )

    rn, bn = _base_norms(red, blue, base_model_dir_red, base_model_dir_blue)
    m = compute_lora_metrics(red, blue, rn, bn)

    written: list[Path] = [
        plot_lora_drift(m, out_dir / "lora_drift.png"),
        plot_lora_delta(m, out_dir / "lora_delta.png"),
        plot_lora_cosine(m, out_dir / "lora_cosine.png"),
    ]
    optional = [
        plot_lora_layer_novelty(m, "red", out_dir / "lora_layer_novelty_red.png"),
        plot_lora_layer_novelty(m, "blue", out_dir / "lora_layer_novelty_blue.png"),
        plot_lora_depth_profile(m, out_dir / "lora_depth_profile.png"),
        plot_lora_relative_drift(m, out_dir / "lora_relative_drift.png", negligible_ratio),
        plot_lora_effective_rank(m, out_dir / "lora_effective_rank.png"),
        plot_lora_path_straightness(m, out_dir / "lora_path_straightness.png"),
    ]
    written += [p for p in optional if p is not None]

    # Write a metrics sidecar next to each figure. plot_paper_figures used to do this
    # when lora ran inside the orchestrator; it is now its own stage, so it owns the
    # export. The heavy per-layer payloads are dropped — they are large, and every
    # figure is reproducible from the scalar series plus the adapters.
    slim = {
        k: v for k, v in m.items()
        if k not in ("red", "blue")
    }
    for team in ("red", "blue"):
        side = dict(m.get(team) or {})
        side.pop("novelty_by_module", None)
        side.pop("depth_profile", None)
        slim[team] = side
    for path in written:
        write_sidecar(
            path, DESCRIPTION, results, slim,
            plot_kwargs={
                "base_model": base_model,
                "base_model_dir_red": base_model_dir_red,
                "base_model_dir_blue": base_model_dir_blue,
                "negligible_ratio": negligible_ratio,
                "expected_iters": expected_iters,
            },
        )
    return written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot LoRA weight-delta evolution across self-play iterations."
    )
    parser.add_argument(
        "--results", nargs="+", required=True, metavar="DIR[:LABEL]",
        help="One or more selfplay result dirs, optionally with :Label suffix.",
    )
    parser.add_argument("--out-dir", default="figures/", metavar="DIR",
                        help="Directory the PNG files are written to.")
    parser.add_argument("--base-model", default=None, metavar="MODEL_ID",
                        help="Expected base model ID (checked against adapter_config.json).")
    parser.add_argument("--expected-iters", type=int, default=None, metavar="N",
                        help="Fail if either red or blue has fewer than N valid adapter "
                             "iters. Prevents silent stale regens over a truncated run.")
    parser.add_argument("--base-model-dir-red", default=None, metavar="DIR",
                        help="On-disk red base model for the ΔW/‖W‖ denominator "
                             "(else auto-resolved against $HF_HOME and model_backup roots).")
    parser.add_argument("--base-model-dir-blue", default=None, metavar="DIR",
                        help="Likewise for the blue base model.")
    parser.add_argument("--negligible-ratio", type=float, default=DEFAULT_NEGLIGIBLE_RATIO,
                        metavar="F",
                        help="Reference line on lora_relative_drift.png (default: 1e-4).")
    args = parser.parse_args()

    results = parse_results_arg(args.results)
    written = plot_lora_diversity(
        results, args.out_dir, args.base_model, args.expected_iters,
        args.base_model_dir_red, args.base_model_dir_blue, args.negligible_ratio,
    )
    print(f"[{DESCRIPTION}]")
    for p in written:
        print(f"  → {p}")


if __name__ == "__main__":
    main()
