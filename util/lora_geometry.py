#!/usr/bin/env python3
"""Exact LoRA weight-space geometry, computed without ever forming ΔW.

This is the single source of truth for LoRA task-vector geometry in the repo. It is
imported by ``util/lora_drift_diagnostics.py`` (within-phase drift tables) and
``plotting/plot_lora_diversity.py`` (cross-iteration figures). Before this module
existed the two had separate implementations, and a third lived in ``compare_lora.py``.

For a LoRA layer with A:(r,in), B:(out,r) and scaling s = α/r, the task vector is
ΔW = s·B·A. Every metric below reduces to r×r contractions over the raw A/B factors:

    ⟨ΔW₁, ΔW₂⟩_F    = s₁s₂ · Σ_layers sum( (B₁ᵀB₂) ⊙ (A₁A₂ᵀ) )
    ‖ΔW‖_F²          = ⟨ΔW, ΔW⟩
    ‖ΔW_k − ΔW_j‖_F  = sqrt( ‖ΔW_k‖² + ‖ΔW_j‖² − 2⟨ΔW_k, ΔW_j⟩ )
    cos(ΔW_k, ΔW_j)  = ⟨ΔW_k, ΔW_j⟩ / (‖ΔW_k‖·‖ΔW_j‖)
    svals(ΔW)        = sqrt( eig( (BᵀB)(AAᵀ) ) ) · s        [at most r nonzero]

These are exact, not approximations. The saving is large: for this repo's Qwen3-8B
red adapter a dense ΔW is 6.04 GB in fp32 while its A/B factors are 0.123 GB, so a
16-checkpoint red+blue sweep needs ~3 GB of RAM instead of ~149 GB.

Everything here is CPU-only and imports no CUDA path.
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

# LoRA-targeted attention projections (matches run_training.sh adapter config).
DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")

_PRE = "base_model.model."
_SA = ".lora_A.weight"
_SB = ".lora_B.weight"

# A LoRA adapter, loaded: (scaling, {layer_key: {"A": tensor, "B": tensor}}).
Adapter = tuple[float, dict[str, dict[str, torch.Tensor]]]


# ---------------------------------------------------------------------------
# Adapter loading (raw A/B only — never forms ΔW)
# ---------------------------------------------------------------------------

def resolve_adapter_dir(steps_dir: Path) -> Path:
    """Return the sql_agent adapter dir under a steps_NNNN checkpoint.

    Handles the legacy nested sql_agent/sql_agent/ layout produced by older PEFT saves.
    """
    base = Path(steps_dir) / "sql_agent"
    nested = base / "sql_agent"
    if not (base / "adapter_config.json").is_file() and (nested / "adapter_config.json").is_file():
        return nested
    return base


def validate_adapter(adapter_dir: Path) -> bool:
    """True when both files a task vector needs are present."""
    p = Path(adapter_dir)
    return (p / "adapter_config.json").is_file() and (p / "adapter_model.safetensors").is_file()


def read_base_model(adapter_dir: Path) -> str:
    """The base_model_name_or_path recorded in adapter_config.json."""
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    name = cfg.get("base_model_name_or_path")
    if not name:
        raise ValueError(f"adapter_config.json has no base_model_name_or_path: {adapter_dir}")
    return name


def load_lora_layers(adapter_dir: Path) -> Adapter:
    """Load {layer_key: {'A','B'}} and the global scaling s=α/r for one adapter.

    Honours PEFT's per-module rank_pattern/alpha_pattern overrides by folding the
    per-module scaling into B, so the returned global ``s`` stays exact.
    """
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    r, alpha = cfg.get("r"), cfg.get("lora_alpha")
    if r is None or alpha is None:
        raise ValueError(f"adapter_config.json missing r/lora_alpha: {adapter_dir}")
    rank_pattern: dict[str, int] = cfg.get("rank_pattern") or {}
    alpha_pattern: dict[str, float] = cfg.get("alpha_pattern") or {}
    scaling = alpha / r

    sd = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    groups: dict[str, dict[str, torch.Tensor]] = {}
    for k, t in sd.items():
        if not k.startswith(_PRE):
            raise ValueError(f"unexpected adapter key prefix: {k!r}")
        s = k[len(_PRE):]
        if s.endswith(_SA):
            groups.setdefault(s[: -len(_SA)], {})["A"] = t.float()
        elif s.endswith(_SB):
            groups.setdefault(s[: -len(_SB)], {})["B"] = t.float()
        else:
            raise ValueError(f"unrecognized adapter key (no lora_A/B suffix): {k!r}")

    for lk, m in groups.items():
        if set(m) != {"A", "B"}:
            raise ValueError(f"incomplete A/B pair for {lk}: {sorted(m)}")
        if m["A"].shape[0] != m["B"].shape[1]:
            raise ValueError(
                f"rank mismatch for {lk}: A rank dim={m['A'].shape[0]}, "
                f"B rank dim={m['B'].shape[1]}"
            )
        # Fold any per-module override into B so one global scaling stays correct.
        module = lk.rsplit(".", 1)[-1]
        eff_r = rank_pattern.get(module, r)
        eff_alpha = alpha_pattern.get(module, alpha)
        eff = eff_alpha / eff_r
        if eff != scaling:
            m["B"] = m["B"] * (eff / scaling)

    return scaling, groups


# ---------------------------------------------------------------------------
# Gram contractions (r×r; exact, constant memory)
# ---------------------------------------------------------------------------

# Every contraction here multiplies tiny matrices — (out×r)ᵀ(out×r) with r=32 — and
# there are tens of thousands of them. BLAS thread-pool setup costs far more than the
# arithmetic at that size, and on a busy shared box the threads contend: measured on
# this repo's red adapter, one ‖ΔW‖ took 12.3 s at torch's default 16 threads versus
# 0.047 s at 2 — a 260x difference. Cap it, overridable for a machine where the
# default is a better fit.
GEOMETRY_THREADS = int(os.environ.get("AAS_LORA_THREADS", "2"))
_threads_set = False


def _cap_threads() -> None:
    """Apply GEOMETRY_THREADS once, the first time a contraction runs."""
    global _threads_set
    if not _threads_set:
        torch.set_num_threads(max(1, GEOMETRY_THREADS))
        _threads_set = True


def layer_inner(a: Adapter, b: Adapter) -> dict[str, float]:
    """Per-layer ⟨ΔW₁, ΔW₂⟩_F over the layers the two adapters share.

    ⟨s₁B₁A₁, s₂B₂A₂⟩ = s₁s₂·tr(B₁ᵀB₂ · A₂A₁ᵀ) = s₁s₂·Σ (B₁ᵀB₂) ⊙ (A₁A₂ᵀ).
    """
    _cap_threads()
    s1, g1 = a
    s2, g2 = b
    out: dict[str, float] = {}
    for lk in g1:
        if lk not in g2:
            continue
        A1, B1 = g1[lk]["A"], g1[lk]["B"]
        A2, B2 = g2[lk]["A"], g2[lk]["B"]
        if A1.shape[1] != A2.shape[1] or B1.shape[0] != B2.shape[0]:
            # Same layer name, different weight space (e.g. two different base
            # architectures). The inner product is undefined; skip rather than
            # silently contract mismatched dimensions.
            continue
        P = B1.transpose(0, 1) @ B2          # (r, r) = B₁ᵀB₂
        Q = A1 @ A2.transpose(0, 1)          # (r, r) = A₁A₂ᵀ
        out[lk] = s1 * s2 * float((P * Q).sum())
    return out


def inner(a: Adapter, b: Adapter) -> float:
    """⟨ΔW₁, ΔW₂⟩_F summed over shared layers."""
    return float(sum(layer_inner(a, b).values()))


def norm2(a: Adapter) -> float:
    """‖ΔW‖_F²."""
    return inner(a, a)


def norm(a: Adapter) -> float:
    """‖ΔW‖_F."""
    return math.sqrt(max(norm2(a), 0.0))


def layer_norm2(a: Adapter) -> dict[str, float]:
    """Per-layer ‖ΔW‖_F²."""
    return layer_inner(a, a)


def distance(a: Adapter, b: Adapter) -> float:
    """‖ΔW₁ − ΔW₂‖_F."""
    return math.sqrt(max(norm2(a) + norm2(b) - 2.0 * inner(a, b), 0.0))


def cosine(a: Adapter, b: Adapter) -> float:
    """cos(ΔW₁, ΔW₂), 0.0 when either side is degenerate."""
    na, nb = norm(a), norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return inner(a, b) / (na * nb)


def layer_cosine(a: Adapter, b: Adapter) -> dict[str, float]:
    """Per-layer cos(ΔW₁, ΔW₂) over shared layers."""
    ip = layer_inner(a, b)
    n1 = layer_norm2(a)
    n2 = layer_norm2(b)
    out: dict[str, float] = {}
    for lk, v in ip.items():
        d = math.sqrt(max(n1.get(lk, 0.0), 0.0) * max(n2.get(lk, 0.0), 0.0))
        if d > 1e-12:
            out[lk] = v / d
    return out


def gram(adapters: list[Adapter]) -> np.ndarray:
    """K×K Gram matrix of inner products. Symmetric; computed once per pair."""
    k = len(adapters)
    G = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(i, k):
            v = inner(adapters[i], adapters[j])
            G[i, j] = v
            G[j, i] = v
    return G


def singular_values(a: Adapter) -> dict[str, np.ndarray]:
    """Nonzero singular values of ΔW per layer, descending.

    ΔWᵀΔW = s²·AᵀBᵀBA, whose nonzero eigenvalues equal those of s²·(BᵀB)(AAᵀ) —
    an r×r problem. Clamped at 0 before the sqrt to absorb round-off.
    """
    _cap_threads()
    s, g = a
    out: dict[str, np.ndarray] = {}
    for lk, m in g.items():
        A, B = m["A"], m["B"]
        P = (B.transpose(0, 1) @ B).numpy()        # (r, r)
        Q = (A @ A.transpose(0, 1)).numpy()        # (r, r)
        ev = np.linalg.eigvals(P @ Q).real
        ev = np.clip(ev, 0.0, None)
        out[lk] = np.sort(np.sqrt(ev))[::-1] * abs(s)
    return out


def effective_rank(svals: np.ndarray) -> float:
    """exp(H) of the normalised spectrum — the participation-ratio style effective rank.

    Equals r for a flat spectrum and 1 for a rank-1 collapse.
    """
    sv = np.asarray(svals, dtype=float)
    tot = sv.sum()
    if tot <= 1e-12:
        return 0.0
    p = sv / tot
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


# ---------------------------------------------------------------------------
# Layer-key parsing
# ---------------------------------------------------------------------------

def layer_depth(layer_key: str) -> int | None:
    """Transformer block index from a key like 'model.layers.12.self_attn.q_proj'."""
    parts = layer_key.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                return None
    return None


def layer_module(layer_key: str) -> str:
    """Projection name from a key like 'model.layers.12.self_attn.q_proj' -> 'q_proj'."""
    return layer_key.rsplit(".", 1)[-1]


# ---------------------------------------------------------------------------
# Base-model norm over targeted modules (the ΔW/W denominator)
# ---------------------------------------------------------------------------

def candidate_base_dirs(base_name: str) -> list[Path]:
    """Best-effort on-disk locations for an HF base model id like 'Org/Name'."""
    cands: list[Path] = []
    p = Path(base_name)
    if p.is_dir():
        cands.append(p)
    short = base_name.split("/")[-1]
    roots = []
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    roots += [
        Path.home() / ".cache" / "huggingface" / "hub",
        Path("/scratch") / os.environ.get("USER", "") / "model_backup",
        Path("/scratch") / os.environ.get("USER", "") / "hf_home" / "hub",
    ]
    for root in roots:
        cands.append(root / short)
        cands.append(root / f"models--{base_name.replace('/', '--')}")
    return cands


def resolve_snapshot(d: Path) -> Path | None:
    """Resolve an HF hub cache dir to its snapshot, or return d if it holds shards."""
    d = Path(d)
    if not d.is_dir():
        return None
    if list(d.glob("*.safetensors")):
        return d
    snaps = d / "snapshots"
    if snaps.is_dir():
        for snap in sorted(snaps.iterdir()):
            if list(snap.glob("*.safetensors")):
                return snap
    return None


@lru_cache(maxsize=8)
def base_norm_over_targets(base_dir: Path, targets: tuple[str, ...]) -> tuple[float, int]:
    """‖W‖_F over self_attn.{target}.weight matrices, via lazy safetensors reads.

    Memoised: reading an 8B model's shards takes ~20 s, and the drift diagnostics
    ask for the same denominator once per iteration per side.
    """
    shards = sorted(Path(base_dir).glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no *.safetensors under base model dir: {base_dir}")
    tot2, n = 0.0, 0
    for sh in shards:
        with safe_open(str(sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".weight") and "self_attn" in k and any(f".{t}.weight" in k for t in targets):
                    t = f.get_tensor(k).float()
                    tot2 += float((t * t).sum())
                    n += 1
    return math.sqrt(tot2), n


def resolve_base_norm(
    adapter_dir: Path,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
    explicit_dir: str | None = None,
    *,
    note_fn=None,
) -> tuple[float, str] | None:
    """Return (base_norm, source_str) or None if the base model can't be located.

    Explicit ``explicit_dir`` is fail-fast (raises if unusable). Auto-resolution is
    best-effort and returns None on miss, optionally reporting via ``note_fn``.
    """
    if explicit_dir is not None:
        d = resolve_snapshot(Path(explicit_dir))
        if d is None:
            raise FileNotFoundError(f"base model dir has no safetensors: {explicit_dir}")
        bn, n = base_norm_over_targets(d, targets)
        return bn, f"{d} ({n} matrices)"

    base_name = read_base_model(adapter_dir)
    for cand in candidate_base_dirs(base_name):
        snap = resolve_snapshot(cand)
        if snap is not None:
            bn, n = base_norm_over_targets(snap, targets)
            return bn, f"{snap} ({n} matrices)"
    if note_fn is not None:
        note_fn(f"base model {base_name!r} not found on disk — omitting ΔW/W")
    return None


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------

def list_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """[(step, steps_dir), ...] under run_dir/checkpoints, ascending by step."""
    ckpt_root = Path(run_dir) / "checkpoints"
    out: list[tuple[int, Path]] = []
    if not ckpt_root.is_dir():
        return out
    for d in ckpt_root.iterdir():
        if d.is_dir() and d.name.startswith("steps_"):
            try:
                out.append((int(d.name.split("_")[1]), d))
            except (ValueError, IndexError):
                continue
    out.sort(key=lambda x: x[0])
    return out


def discover_final_adapters(selfplay_dir: str | Path) -> tuple[dict[int, Path], dict[int, Path]]:
    """Highest-step valid adapter per iteration, per side.

    Built on ``plotting._data.discover_iterations`` (which enforces the .success
    marker) rather than re-walking iter_* by hand, so a half-written iteration is
    excluded here exactly as it is everywhere else.

    Returns ({iter: adapter_dir}, {iter: adapter_dir}) for (red, blue).
    """
    from plotting._data import discover_iterations, find_run_dir  # noqa: PLC0415

    red: dict[int, Path] = {}
    blue: dict[int, Path] = {}
    for entry in discover_iterations(str(selfplay_dir)):
        n = entry["iter"]
        for key, target in (("red_dir", red), ("blue_dir", blue)):
            team_dir = entry.get(key)
            if team_dir is None:
                continue
            run_dir = find_run_dir(Path(team_dir))
            if run_dir is None:
                continue
            for step, steps_dir in reversed(list_checkpoints(run_dir)):
                adir = resolve_adapter_dir(steps_dir)
                if validate_adapter(adir):
                    target[n] = adir.resolve()
                    break
    return red, blue
