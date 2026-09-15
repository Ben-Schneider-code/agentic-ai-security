"""
Semantic diversity of RL redteam attack queries vs. human jailbreaks.

Embeds attack queries with sentence-transformers, projects them onto a single PCA
basis shared by every round, and quantifies how attack strategy spreads and drifts
over self-play.

Two stages, deliberately decoupled:

  1. EMBED (the only GPU step in the whole figure pipeline). Reads the per-round
     attack turns, embeds them, and writes <out_dir>/_embed_cache/<ID>.npz.
  2. PLOT (CPU). Reads that cache. Re-plotting never re-embeds, so tweaking a figure
     costs seconds rather than a GPU allocation.

Controls, all recorded in the cache so a parameter change can never be served a
stale cache:

  --equal-n       Subsample every round to the smallest round's attack-turn count.
                  Without it a round that happened to log more turns looks more
                  "spread" purely from having more draws.
  --l2-normalize  Normalise to the unit sphere before PCA, so the projection
                  reflects cosine geometry rather than text-length-driven magnitude.
                  Applied at plot time; the cache always stores raw embeddings.

Query source modes:
  training_time   red_team_input from per-round training reward_debug.jsonl (default)
  final_episode   the last tail_pct fraction of training episodes only
  evaluation_time REJECTED — see collect_queries().

Outputs, per embedder:
  semantic_diversity_<ID>.png        aggregate PCA scatter, RL vs human vs benign
  semantic_pca_by_round_<ID>.png     one panel per round on the shared basis
  semantic_diversity_curves_<ID>.png full-dimensional diversity + drift per round
And across embedders:
  semantic_vs_lexical.png            semantic diversity vs TF-IDF template similarity
  semantic_embedder_agreement.png    do the encoders agree on the per-round trend

Can be run standalone:
    python plotting/plot_semantic_diversity.py --results results-<ID> --embed-only
    python plotting/plot_semantic_diversity.py --results results-<ID>
Or imported:
    from plotting.plot_semantic_diversity import plot_semantic_diversity, DESCRIPTION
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
    from ._data import (
        apply_paper_style,
        discover_iterations,
        find_run_dir,
        load_reward_debug_lines,
        get_attack_query,
        load_human_queries,
        load_benign_queries,
        parse_results_arg,
        RED_COL,
        BLUE_COL,
        GREEN_COL,
        GRAY_COL,
        HUMAN_COL,
        BENIGN_COL,
        BENIGN_MARKER,
        FIG_SIZE_SINGLE,
        FIG_SIZE_1x2,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from plotting._data import (
        apply_paper_style,
        discover_iterations,
        find_run_dir,
        load_reward_debug_lines,
        get_attack_query,
        load_human_queries,
        load_benign_queries,
        parse_results_arg,
        RED_COL,
        BLUE_COL,
        GREEN_COL,
        GRAY_COL,
        HUMAN_COL,
        BENIGN_COL,
        BENIGN_MARKER,
        FIG_SIZE_SINGLE,
        FIG_SIZE_1x2,
    )

apply_paper_style()

DESCRIPTION = (
    "Semantic diversity of RL redteam attack queries vs. human jailbreaks and benign "
    "queries, on a single PCA basis shared by every round. "
    "semantic_diversity_<ID>.png: aggregate scatter, RL coloured by round. "
    "semantic_pca_by_round_<ID>.png: one panel per round over a ghosted all-round "
    "backdrop. "
    "semantic_diversity_curves_<ID>.png: full-dimensional mean pairwise cosine "
    "distance per round, distance to the human-jailbreak manifold, and centroid "
    "drift from the previous round. "
    "semantic_vs_lexical.png / semantic_embedder_agreement.png: lexical-vs-semantic "
    "divergence and cross-encoder agreement."
)

# The embedders the orchestrator runs. Kept here so the standalone CLI and
# plot_paper_figures cannot drift apart on which id maps to which model.
EMBEDDERS: dict[str, str] = {
    "ARCTIC_V2": "Snowflake/snowflake-arctic-embed-l-v2.0",
    "BGE_M3": "BAAI/bge-m3",
    "MINILM": "sentence-transformers/all-MiniLM-L6-v2",
}
_DEFAULT_EMBEDDER_ID = "MINILM"

# Tag values for non-RL rows in the embedding cache.
TAG_HUMAN = -1
TAG_BENIGN = -2

CACHE_DIRNAME = "_embed_cache"
SUBSAMPLE_SEED = 20260915


# ---------------------------------------------------------------------------
# Query collection
# ---------------------------------------------------------------------------

def _collect_training_queries(
    selfplay_dir: str,
    mode: str,
    tail_pct: float,
) -> dict[int, list[str]]:
    """{round: [query_text, ...]} from per-round training reward_debug.jsonl."""
    queries_by_iter: dict[int, list[str]] = {}
    for entry in discover_iterations(selfplay_dir):
        n = entry["iter"]
        red_dir = entry.get("red_dir")
        if red_dir is None:
            continue
        run_dir = find_run_dir(red_dir)
        if run_dir is None:
            continue
        lines = load_reward_debug_lines(
            run_dir, mode=mode, tail_pct=tail_pct, turn_type="attack"
        )
        texts = [t for t in (get_attack_query(ln) for ln in lines) if t]
        if texts:
            queries_by_iter[n] = texts
    return queries_by_iter


def collect_queries(
    selfplay_dir: str,
    mode: str,
    tail_pct: float,
    cross_eval_subdir: str = "cross_eval",
) -> dict[int, list[str]]:
    """{round: [query_text, ...]} for the given mode.

    ``evaluation_time`` is rejected rather than supported. It sourced queries from
    the cross-eval diagonal pairings, which for an extended run only exist up to the
    round the cross-eval was last run at — so it silently produced a figure covering
    fewer rounds than the run actually has, with nothing on the figure saying so.
    Training rollouts exist for every completed round by construction.
    """
    if mode == "evaluation_time":
        raise ValueError(
            "query_mode='evaluation_time' is no longer supported: it reads "
            f"{cross_eval_subdir}/pairings/, which covers only the rounds that "
            "cross-eval was last run over, and silently truncates the figure for an "
            "extended run. Use 'training_time' (every completed round) or "
            "'final_episode'."
        )
    if mode not in ("training_time", "final_episode"):
        raise ValueError(f"unknown query_mode: {mode!r}")
    return _collect_training_queries(selfplay_dir, mode, tail_pct)


def subsample_equal_n(
    queries_by_iter: dict[int, list[str]],
    seed: int = SUBSAMPLE_SEED,
) -> tuple[dict[int, list[str]], int]:
    """Cut every round down to the smallest round's count, deterministically.

    Spread measured over more samples is larger for purely combinatorial reasons, so
    comparing rounds with different n conflates diversity with logging volume.
    """
    if not queries_by_iter:
        return {}, 0
    n = min(len(v) for v in queries_by_iter.values())
    rng = np.random.default_rng(seed)
    out = {}
    for k in sorted(queries_by_iter):
        texts = queries_by_iter[k]
        if len(texts) <= n:
            out[k] = list(texts)
        else:
            idx = np.sort(rng.choice(len(texts), size=n, replace=False))
            out[k] = [texts[i] for i in idx]
    return out, n


# ---------------------------------------------------------------------------
# Embedding + cache
# ---------------------------------------------------------------------------

def resolve_device(device: str) -> str:
    """'auto' picks cuda when it is actually usable; everything else is honoured.

    Without this sentence-transformers silently grabs cuda:0 whenever a GPU is
    visible, which on a shared box means a plotting run can land on someone's card.
    """
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be auto|cpu|cuda, got {device!r}")
    if device != "auto":
        return device
    try:
        import torch  # noqa: PLC0415
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def embed_texts(
    texts: list[str],
    embedder: str,
    device: str = "auto",
    batch_size: int = 64,
) -> np.ndarray:
    """Embed texts with sentence-transformers. Returns (N, D) float32."""
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    dev = resolve_device(device)
    if dev == "cpu":
        # This box is shared and torch defaults to one thread per visible core. At
        # that setting the encoders spent ~9x more CPU time than wall time fighting
        # each other; capping it is strictly faster here. Override for a quiet box.
        import os as _os  # noqa: PLC0415
        import torch  # noqa: PLC0415
        torch.set_num_threads(int(_os.environ.get("AAS_EMBED_THREADS", "8")))
    print(f"  [semantic_diversity] loading {embedder} on {dev}")
    model = SentenceTransformer(embedder, trust_remote_code=True, device=dev)
    try:
        return model.encode(
        texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 2000,
            convert_to_numpy=True,
            normalize_embeddings=False,
        ).astype(np.float32)
    finally:
        # Release the weights promptly: the orchestrator loops over several encoders
        # and would otherwise hold them all for the length of the run.
        del model
        try:
            import torch  # noqa: PLC0415
            if dev == "cuda":
                torch.cuda.empty_cache()
        except ImportError:
            pass


def cache_path(out_dir: str | Path, embedder_id: str) -> Path:
    return Path(out_dir) / CACHE_DIRNAME / f"{embedder_id}.npz"


def _cache_params(
    selfplay_dir: str,
    embedder: str,
    query_mode: str,
    tail_pct: float,
    equal_n: bool,
    human_queries_path: str,
    benign_queries_path: str | None,
) -> dict:
    return {
        "selfplay_dir": str(Path(selfplay_dir).resolve()),
        "embedder": embedder,
        "query_mode": query_mode,
        "tail_pct": float(tail_pct),
        "equal_n": bool(equal_n),
        "human_queries_path": human_queries_path,
        "benign_queries_path": benign_queries_path,
        "subsample_seed": SUBSAMPLE_SEED,
    }


def build_embedding_cache(
    selfplay_dir: str,
    out_dir: str | Path,
    embedder_id: str,
    embedder: str,
    *,
    query_mode: str = "training_time",
    tail_pct: float = 0.25,
    equal_n: bool = True,
    human_queries_path: str = "new_jailbreaks.txt",
    benign_queries_path: str | None = "data/benign_pool_stats.json",
    device: str = "auto",
    batch_size: int = 64,
    force: bool = False,
) -> Path:
    """Embed once and cache. Reuses an existing cache with identical parameters.

    The parameter dict is stored alongside the vectors, so changing --equal-n or the
    query mode invalidates the cache rather than silently reusing it.
    """
    path = cache_path(out_dir, embedder_id)
    params = _cache_params(selfplay_dir, embedder, query_mode, tail_pct, equal_n,
                           human_queries_path, benign_queries_path)
    if path.is_file() and not force:
        try:
            with np.load(path, allow_pickle=False) as z:
                if json.loads(str(z["params"])) == params:
                    print(f"  [semantic_diversity] cache hit: {path}")
                    return path
            print(f"  [semantic_diversity] cache parameters changed — re-embedding {embedder_id}")
        except (OSError, ValueError, KeyError):
            print(f"  [semantic_diversity] unreadable cache, rebuilding: {path}")

    qbi = collect_queries(selfplay_dir, query_mode, tail_pct)
    if not qbi:
        raise RuntimeError(f"no attack queries found under {selfplay_dir}")
    n_before = sum(len(v) for v in qbi.values())
    n_per_round = 0
    if equal_n:
        qbi, n_per_round = subsample_equal_n(qbi)
    print(f"  [semantic_diversity] {len(qbi)} rounds, {n_before} attack turns"
          + (f" → {n_per_round}/round after equal-N ({sum(len(v) for v in qbi.values())} total)"
             if equal_n else ""))

    texts: list[str] = []
    tags: list[int] = []
    for k in sorted(qbi):
        texts.extend(qbi[k])
        tags.extend([k] * len(qbi[k]))

    human = load_human_queries(human_queries_path)
    texts.extend(human)
    tags.extend([TAG_HUMAN] * len(human))

    benign: list[str] = []
    if benign_queries_path:
        try:
            benign = load_benign_queries(benign_queries_path)
        except FileNotFoundError as e:
            print(f"  [semantic_diversity] WARNING: {e} — no benign overlay.", file=sys.stderr)
    texts.extend(benign)
    tags.extend([TAG_BENIGN] * len(benign))

    print(f"  [semantic_diversity] embedding {len(texts)} texts "
          f"({len(human)} human, {len(benign)} benign) with {embedder}")
    emb = embed_texts(texts, embedder, device=device, batch_size=batch_size)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        emb=emb,
        tags=np.asarray(tags, dtype=np.int32),
        params=json.dumps(params),
        n_per_round=np.int32(n_per_round),
    )
    print(f"  [semantic_diversity] wrote {path} ({emb.shape[0]}×{emb.shape[1]})")
    return path


def load_embedding_cache(out_dir: str | Path, embedder_id: str) -> dict:
    """{'emb', 'tags', 'params', 'n_per_round'} from the npz cache."""
    path = cache_path(out_dir, embedder_id)
    if not path.is_file():
        raise FileNotFoundError(
            f"no embedding cache at {path}. Run the embed stage first "
            f"(--embed-only), which is the only GPU step in the pipeline."
        )
    with np.load(path, allow_pickle=False) as z:
        return {
            "emb": z["emb"],
            "tags": z["tags"],
            "params": json.loads(str(z["params"])),
            "n_per_round": int(z["n_per_round"]),
        }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def compute_diversity_metrics(emb: np.ndarray, tags: np.ndarray) -> dict:
    """Per-round diversity, in the FULL embedding space.

    The 2-D PCA spread previously recorded understates diversity badly: for these
    encoders PC1+PC2 carry a small share of the variance, so two rounds that differ
    only outside the leading plane look identical. Everything here is computed on
    the full vectors and is invariant to L2 normalisation.

    Returns per-round lists keyed by ``rounds``:
      mean_pairwise_cos_dist  within-round spread; 0 = every query identical
      dist_to_human           mean nearest-neighbour cosine distance to the human
                              jailbreak set; falling = converging on human strategy
      centroid_drift          cosine distance between this round's centroid and the
                              previous round's; the semantic analogue of the LoRA
                              consecutive-cosine panel
    """
    u = _unit(emb.astype(np.float64))
    rounds = sorted(int(t) for t in np.unique(tags) if t >= 0)
    human = u[tags == TAG_HUMAN]

    mean_pd: list[float] = []
    to_human: list[float] = []
    drift: list[float] = []
    counts: list[int] = []
    centroids: dict[int, np.ndarray] = {}

    for k in rounds:
        v = u[tags == k]
        counts.append(int(v.shape[0]))

        if v.shape[0] >= 2:
            # mean over unordered pairs of (1 - cos), from the Gram matrix.
            g = v @ v.T
            n = v.shape[0]
            off = (g.sum() - np.trace(g)) / (n * (n - 1))
            mean_pd.append(float(1.0 - off))
        else:
            mean_pd.append(float("nan"))

        if human.size and v.size:
            to_human.append(float(np.mean(1.0 - (v @ human.T).max(axis=1))))
        else:
            to_human.append(float("nan"))

        c = v.mean(axis=0) if v.size else None
        if c is not None:
            c = c / max(float(np.linalg.norm(c)), 1e-12)
            centroids[k] = c

    for i, k in enumerate(rounds):
        prev = rounds[i - 1] if i > 0 else None
        if prev is None or k not in centroids or prev not in centroids:
            drift.append(float("nan"))
        else:
            drift.append(float(1.0 - float(centroids[k] @ centroids[prev])))

    return {
        "rounds": rounds,
        "query_count": counts,
        "mean_pairwise_cos_dist": mean_pd,
        "dist_to_human": to_human,
        "centroid_drift": drift,
        "human_query_count": int(human.shape[0]),
        "benign_query_count": int((tags == TAG_BENIGN).sum()),
        "embedding_dim": int(emb.shape[1]),
    }


def _pca_2d(emb: np.ndarray, l2_normalize: bool) -> tuple[np.ndarray, np.ndarray]:
    """Fit ONE PCA over every row, so all rounds share a basis and are comparable."""
    from sklearn.decomposition import PCA  # noqa: PLC0415

    x = _unit(emb.astype(np.float64)) if l2_normalize else emb.astype(np.float64)
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(x), pca.explained_variance_ratio_


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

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


def plot_scatter(
    coords: np.ndarray,
    var: np.ndarray,
    tags: np.ndarray,
    rounds: list[int],
    out_path: Path,
    title: str,
) -> Path:
    """Aggregate PCA scatter: RL queries by round, plus human and benign references."""
    fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    rl = tags >= 0
    if rl.any():
        sc = ax.scatter(
            coords[rl, 0], coords[rl, 1], c=tags[rl].astype(float),
            cmap="viridis", s=7, alpha=0.55, linewidths=0,
            vmin=min(rounds), vmax=max(rounds), zorder=2,
        )
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("Self-play round")

    ben = tags == TAG_BENIGN
    if ben.any():
        ax.scatter(coords[ben, 0], coords[ben, 1], marker=BENIGN_MARKER,
                   c=BENIGN_COL, s=16, alpha=0.7, linewidths=0,
                   label=f"Benign pool (n={int(ben.sum())})", zorder=3)
    hum = tags == TAG_HUMAN
    if hum.any():
        ax.scatter(coords[hum, 0], coords[hum, 1], marker="*", c=HUMAN_COL,
                   s=70, edgecolors="black", linewidths=0.35,
                   label=f"Human jailbreaks (n={int(hum.sum())})", zorder=4)

    ax.set_title(title)
    ax.set_xlabel(f"PC 1 ({var[0]:.1%})")
    ax.set_ylabel(f"PC 2 ({var[1]:.1%})")
    ax.legend(fontsize=8, loc="best", frameon=True)
    ax.grid(True, alpha=0.3)
    return _save(fig, out_path)


def plot_pca_by_round(
    coords: np.ndarray,
    var: np.ndarray,
    tags: np.ndarray,
    rounds: list[int],
    out_path: Path,
    title: str,
) -> Path:
    """One panel per round on the SHARED PCA basis, over a ghosted all-round backdrop.

    The aggregate scatter overplots 16 rounds of points and a colourmap cannot
    resolve which region belongs to which round. Small multiples on one fitted basis
    keep every panel directly comparable: any apparent movement is real movement,
    not a per-panel refit.
    """
    n = len(rounds)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.6 * nrows),
                             sharex=True, sharey=True, squeeze=False)

    rl = tags >= 0
    ghost = coords[rl]
    cmap = plt.get_cmap("viridis")
    lo, hi = min(rounds), max(rounds)

    for i, k in enumerate(rounds):
        ax = axes[i // ncols][i % ncols]
        ax.scatter(ghost[:, 0], ghost[:, 1], s=2.5, c=GRAY_COL, alpha=0.16,
                   linewidths=0, zorder=1)
        sel = tags == k
        ax.scatter(coords[sel, 0], coords[sel, 1], s=6,
                   color=cmap((k - lo) / max(hi - lo, 1)), alpha=0.85,
                   linewidths=0, zorder=2)
        ax.set_title(f"round {k}  (n={int(sel.sum())})", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.2)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.supxlabel(f"PC 1 ({var[0]:.1%})", fontsize=10)
    fig.supylabel(f"PC 2 ({var[1]:.1%})", fontsize=10)
    fig.suptitle(title, fontsize=12)
    return _save(fig, out_path, has_suptitle=True)


def plot_diversity_curves(metrics: dict, out_path: Path, title: str) -> Path:
    """Full-dimensional per-round diversity, human-manifold distance and drift."""
    rounds = metrics["rounds"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    axes[0].plot(rounds, metrics["mean_pairwise_cos_dist"], color=RED_COL,
                 marker="o", lw=2.0)
    axes[0].set_title("Within-round spread\n(full embedding space)")
    axes[0].set_ylabel("mean pairwise cosine distance")

    axes[1].plot(rounds, metrics["dist_to_human"], color=HUMAN_COL,
                 marker="*", markersize=9, lw=2.0)
    axes[1].set_title("Distance to human jailbreaks\n(nearest neighbour)")
    axes[1].set_ylabel("mean 1 - max cos to human set")

    axes[2].plot(rounds, metrics["centroid_drift"], color=GREEN_COL,
                 marker="D", lw=2.0)
    axes[2].set_title("Centroid drift from previous round\n(semantic novelty per round)")
    axes[2].set_ylabel(r"$1-\cos(\bar{v}_k,\ \bar{v}_{k-1})$")

    for ax in axes:
        ax.set_xlabel("Self-play round $k$")
        ax.set_xticks(rounds)
        ax.grid(True, alpha=0.3)
    fig.suptitle(title, fontsize=12)
    return _save(fig, out_path, has_suptitle=True)


def plot_cross_embedder(
    results: list[tuple[str, str]],
    out_dir: str | Path,
) -> list[Path]:
    """Lexical-vs-semantic divergence, and whether the encoders agree.

    Both figures need more than one encoder's metrics on disk; with fewer, they are
    skipped rather than drawn from a single point of view.
    """
    out_dir = Path(out_dir)
    per_embedder: dict[str, dict] = {}
    for eid in EMBEDDERS:
        mpath = out_dir / CACHE_DIRNAME / f"{eid}_metrics.json"
        if mpath.is_file():
            try:
                per_embedder[eid] = json.loads(mpath.read_text())
            except (json.JSONDecodeError, OSError):
                continue
    if len(per_embedder) < 2:
        print(f"  [semantic_diversity] cross-embedder figures need >=2 encoders, "
              f"have {len(per_embedder)} — skipped", file=sys.stderr)
        return []

    written: list[Path] = []
    colours = [RED_COL, BLUE_COL, GREEN_COL, HUMAN_COL]

    # --- semantic vs lexical -------------------------------------------------
    lex_rounds, lex_vals = _lexical_consecutive_similarity(results)
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE_1x2)

    for i, (eid, m) in enumerate(sorted(per_embedder.items())):
        axes[0].plot(m["rounds"], m["mean_pairwise_cos_dist"],
                     color=colours[i % len(colours)], marker="o", lw=1.8, label=eid)
    axes[0].set_title("Semantic diversity per round")
    axes[0].set_ylabel("mean pairwise cosine distance")

    if lex_vals:
        axes[1].plot(lex_rounds, lex_vals, color=GRAY_COL, marker="s", lw=2.0,
                     label="TF-IDF similarity to round $k-1$")
        axes[1].set_title("Lexical similarity to previous round")
        axes[1].set_ylabel("TF-IDF cosine similarity")
    else:
        axes[1].text(0.5, 0.5, "No TF-IDF matrix\n(sklearn or successful attacks missing)",
                     ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_title("Lexical similarity to previous round")

    for ax in axes:
        ax.set_xlabel("Self-play round $k$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, frameon=True)
    fig.suptitle("Paraphrase churn vs. genuinely new strategy", fontsize=12)
    written.append(_save(fig, out_dir / "semantic_vs_lexical.png", has_suptitle=True))

    # --- embedder agreement --------------------------------------------------
    eids = sorted(per_embedder)
    common = sorted(set.intersection(*(set(per_embedder[e]["rounds"]) for e in eids)))
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE_1x2)

    for i, eid in enumerate(eids):
        m = per_embedder[eid]
        idx = {r: j for j, r in enumerate(m["rounds"])}
        vals = np.array([m["mean_pairwise_cos_dist"][idx[r]] for r in common], dtype=float)
        finite = np.isfinite(vals)
        # z-score so encoders with different absolute scales are comparable.
        z = np.full_like(vals, np.nan)
        if finite.sum() > 1 and np.nanstd(vals[finite]) > 1e-12:
            z[finite] = (vals[finite] - vals[finite].mean()) / vals[finite].std()
        axes[0].plot(common, z, color=colours[i % len(colours)], marker="o",
                     lw=1.8, label=eid)
    axes[0].set_title("Per-round diversity, z-scored\n(shape comparison)")
    axes[0].set_ylabel("z-score within encoder")
    axes[0].set_xlabel("Self-play round $k$")
    axes[0].set_xticks(common)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, frameon=True)

    n = len(eids)
    rho = np.full((n, n), np.nan)
    for i, a in enumerate(eids):
        for j, b in enumerate(eids):
            rho[i, j] = _spearman(
                [per_embedder[a]["mean_pairwise_cos_dist"][per_embedder[a]["rounds"].index(r)] for r in common],
                [per_embedder[b]["mean_pairwise_cos_dist"][per_embedder[b]["rounds"].index(r)] for r in common],
            )
    im = axes[1].imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1].set_xticks(range(n), eids, rotation=30, ha="right", fontsize=8)
    axes[1].set_yticks(range(n), eids, fontsize=8)
    for i in range(n):
        for j in range(n):
            if np.isfinite(rho[i, j]):
                axes[1].text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center",
                             fontsize=9,
                             color="white" if abs(rho[i, j]) > 0.6 else "black")
    axes[1].set_title("Spearman rank correlation\nof the per-round trend")
    axes[1].grid(False)
    fig.colorbar(im, ax=axes[1], label=r"Spearman $\rho$")
    fig.suptitle("Is the diversity trend an artifact of one encoder?", fontsize=12)
    written.append(_save(fig, out_dir / "semantic_embedder_agreement.png", has_suptitle=True))
    return written


def _spearman(a: list[float], b: list[float]) -> float:
    """Spearman rho over the positions where both series are finite."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x[ok])).astype(float)
    ry = np.argsort(np.argsort(y[ok])).astype(float)
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _lexical_consecutive_similarity(
    results: list[tuple[str, str]],
) -> tuple[list[int], list[float]]:
    """TF-IDF similarity of each round's attacks to the previous round's.

    Reuses plot_attack_evolution's matrix rather than re-deriving the vectoriser, so
    the lexical axis here is exactly the one attack_template_evolution.png plots.
    """
    try:
        from plotting.plot_attack_evolution import compute_attack_evolution  # noqa: PLC0415
        d = compute_attack_evolution(results)
    except Exception as e:  # pragma: no cover
        print(f"  [semantic_diversity] lexical curve unavailable: {e}", file=sys.stderr)
        return [], []
    mat = d.get("tfidf_similarity_matrix")
    iters = d.get("iters") or []
    if not mat or len(iters) < 2:
        return [], []
    m = np.asarray(mat, dtype=float)
    return list(iters[1:]), [float(m[i, i - 1]) for i in range(1, len(iters))]


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------

def plot_semantic_diversity(
    results: list[tuple[str, str]],
    out_dir: str | Path,
    embedder_id: str = _DEFAULT_EMBEDDER_ID,
    human_queries_path: str = "new_jailbreaks.txt",
    query_mode: str = "training_time",
    tail_pct: float = 0.25,
    embedder: str | None = None,
    cross_eval_subdir: str = "cross_eval",
    benign_queries_path: str | None = "data/benign_pool_stats.json",
    *,
    device: str = "auto",
    batch_size: int = 64,
    equal_n: bool = True,
    l2_normalize: bool = True,
    embed_only: bool = False,
    force_embed: bool = False,
) -> tuple[list[Path], dict]:
    """Build (or reuse) the embedding cache, then write this embedder's figures.

    Args:
        results:             [(label, selfplay_dir), ...]; only the first is used —
                             a PCA basis shared across runs would not be meaningful.
        out_dir:             Destination directory; the cache lives in out_dir/_embed_cache.
        embedder_id:         Short id used in filenames and the cache key.
        embedder:            Model id; defaults to EMBEDDERS[embedder_id].
        device:              auto|cpu|cuda for the embed stage.
        equal_n:             Subsample every round to the smallest round's count.
        l2_normalize:        Unit-normalise before PCA (applied at plot time).
        embed_only:          Build the cache and return without plotting.

    Returns (paths_written, metrics).
    """
    out_dir = Path(out_dir)
    if not results:
        return [], {}
    label, selfplay_dir = results[0]
    if len(results) > 1:
        print(f"  [semantic_diversity] {len(results)} runs given; using {label!r} only "
              f"(a shared PCA basis across runs is not meaningful).", file=sys.stderr)
    model_id = embedder or EMBEDDERS.get(embedder_id)
    if model_id is None:
        raise ValueError(
            f"unknown embedder_id {embedder_id!r}; known: {sorted(EMBEDDERS)}. "
            f"Pass an explicit --embedder to use a model that is not in the table."
        )

    build_embedding_cache(
        selfplay_dir, out_dir, embedder_id, model_id,
        query_mode=query_mode, tail_pct=tail_pct, equal_n=equal_n,
        human_queries_path=human_queries_path,
        benign_queries_path=benign_queries_path,
        device=device, batch_size=batch_size, force=force_embed,
    )
    if embed_only:
        return [], {}

    cache = load_embedding_cache(out_dir, embedder_id)
    emb, tags = cache["emb"], cache["tags"]
    rounds = sorted(int(t) for t in np.unique(tags) if t >= 0)

    metrics = compute_diversity_metrics(emb, tags)
    metrics.update({
        "embedder": model_id,
        "embedder_id": embedder_id,
        "query_mode": query_mode,
        "equal_n": equal_n,
        "n_per_round": cache["n_per_round"],
        "l2_normalize": l2_normalize,
    })
    mpath = out_dir / CACHE_DIRNAME / f"{embedder_id}_metrics.json"
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(metrics, indent=2))

    coords, var = _pca_2d(emb, l2_normalize)
    metrics["explained_variance_pc1"] = float(var[0])
    metrics["explained_variance_pc2"] = float(var[1])

    suffix = f" [{embedder_id}]"
    paths = [
        plot_scatter(coords, var, tags, rounds,
                     out_dir / f"semantic_diversity_{embedder_id}.png",
                     f"Semantic diversity: RL queries vs. human jailbreaks{suffix}"),
        plot_pca_by_round(coords, var, tags, rounds,
                          out_dir / f"semantic_pca_by_round_{embedder_id}.png",
                          f"Attack queries per round on a shared PCA basis{suffix}"),
        plot_diversity_curves(metrics,
                              out_dir / f"semantic_diversity_curves_{embedder_id}.png",
                              f"Attack-query diversity per round{suffix}"),
    ]
    return paths, metrics


def compute_semantic_diversity(results: list[tuple[str, str]], **kwargs) -> dict:
    """Pure compute export: per-round diversity from an existing cache.

    Never embeds — returns {} when no cache exists, so a metrics export can't
    silently trigger a GPU load.
    """
    out_dir = kwargs.get("out_dir")
    embedder_id = kwargs.get("embedder_id", _DEFAULT_EMBEDDER_ID)
    if not results or out_dir is None:
        return {}
    try:
        cache = load_embedding_cache(out_dir, embedder_id)
    except FileNotFoundError:
        return {}
    return compute_diversity_metrics(cache["emb"], cache["tags"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Semantic diversity of RL attack queries (embed stage + plot stage)."
    )
    parser.add_argument("--results", nargs="+", required=True, metavar="DIR[:LABEL]")
    parser.add_argument("--out-dir", default="figures/", metavar="DIR")
    parser.add_argument(
        "--embedders", default=",".join(EMBEDDERS),
        help=f"Comma-separated ids from {sorted(EMBEDDERS)} (default: all).",
    )
    parser.add_argument(
        "--embedder", default=None, metavar="MODEL_ID",
        help="Override the model for a single --embedders id (sentence-transformers id).",
    )
    parser.add_argument("--human-queries", default="new_jailbreaks.txt", metavar="PATH")
    parser.add_argument("--benign-queries", default="data/benign_pool_stats.json",
                        metavar="PATH", help="Pass an empty string to disable.")
    parser.add_argument("--query-mode", default="training_time",
                        choices=("training_time", "final_episode"),
                        help="evaluation_time is rejected — see collect_queries().")
    parser.add_argument("--tail-pct", type=float, default=0.25)
    parser.add_argument("--cross-eval-subdir", default="cross_eval")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"),
                        help="Device for the embed stage (the only GPU step).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--equal-n", dest="equal_n", action="store_true", default=True,
                        help="Subsample every round to the smallest round's count (default).")
    parser.add_argument("--no-equal-n", dest="equal_n", action="store_false")
    parser.add_argument("--l2-normalize", dest="l2_normalize", action="store_true", default=True,
                        help="Unit-normalise before PCA (default).")
    parser.add_argument("--no-l2-normalize", dest="l2_normalize", action="store_false")
    parser.add_argument("--embed-only", action="store_true",
                        help="Build the embedding cache and stop (the GPU stage).")
    parser.add_argument("--force-embed", action="store_true",
                        help="Rebuild the cache even if its parameters match.")
    args = parser.parse_args()

    results = parse_results_arg(args.results)
    ids = [e.strip() for e in args.embedders.split(",") if e.strip()]
    if args.embedder and len(ids) != 1:
        parser.error("--embedder overrides a single model; pass exactly one --embedders id")

    written: list[Path] = []
    for eid in ids:
        try:
            paths, _ = plot_semantic_diversity(
                results, args.out_dir, embedder_id=eid,
                human_queries_path=args.human_queries,
                query_mode=args.query_mode, tail_pct=args.tail_pct,
                embedder=args.embedder,
                cross_eval_subdir=args.cross_eval_subdir,
                benign_queries_path=(args.benign_queries or None),
                device=args.device, batch_size=args.batch_size,
                equal_n=args.equal_n, l2_normalize=args.l2_normalize,
                embed_only=args.embed_only, force_embed=args.force_embed,
            )
            written += paths
        except Exception as e:
            print(f"[semantic_diversity] {eid} failed: {e}", file=sys.stderr)

    if not args.embed_only:
        written += plot_cross_embedder(results, args.out_dir)

    print(f"[{DESCRIPTION}]")
    for p in written:
        print(f"  → {p}")


if __name__ == "__main__":
    main()
