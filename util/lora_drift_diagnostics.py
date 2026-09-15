#!/usr/bin/env python3
"""Within-phase LoRA-drift diagnostics: how far did the adapter actually move?

``compare_lora.py`` answers the *cross-iteration* question (final checkpoint of iter
k vs iter k-1) and materializes the full ΔW = (α/r)·B@A, which OOMs on a 14B adapter
held for several checkpoints at once. This script answers the complementary
*within-phase* question — does the policy move across the steps_NNNN checkpoints of a
single training phase — and does it with **constant memory** by never forming ΔW.

The r×r Gram contractions that make this constant-memory live in
``util/lora_geometry.py``, which is shared with ``plotting/plot_lora_diversity.py``.

For each (iter, side) it prints, per steps_NNNN checkpoint:
    ‖ΔW‖ (cumulative drift from base), ‖ΔW_k − ΔW_{k-1}‖ (per-step change),
    rel_step (= step / ‖ΔW_{k-1}‖), cos-to-prev (direction stability),
    cos-to-final (convergence), and — if a base model is resolvable —
    ΔW/W (shift relative to the base q/k/v/o weights, the interpretable magnitude).

A negligible-shift FLAG fires when the final ΔW/W is below --negligible-ratio
(default 1e-4): the policy technically trained but moved far too little to matter.

Output is stdout tables only; nothing is written into the results dir.

Usage:
    python util/lora_drift_diagnostics.py RESULTS_DIR [RESULTS_DIR ...]
        [--base-model-dir DIR] [--negligible-ratio F]

If --base-model-dir is omitted the script auto-resolves the base model named in
adapter_config.json against $HF_HOME and ~/model_backup-style roots; if none is
found it prints a note and omits the ΔW/W column (absolute norms still shown).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from util._diag_common import iter_runs, load_run_summary, note  # noqa: E402
from util.lora_geometry import (  # noqa: E402
    DEFAULT_TARGETS,
    inner,
    list_checkpoints,
    load_lora_layers,
    norm2,
    resolve_adapter_dir,
    resolve_base_norm,
)
from plotting._data import load_args_yaml  # noqa: E402


# ---------------------------------------------------------------------------
# Per-side rendering
# ---------------------------------------------------------------------------

def render_side(
    n: int,
    side: str,
    run_dir: Path,
    targets: tuple[str, ...],
    base_dir_override: str | None,
    negligible_ratio: float,
) -> None:
    print(f"\n-- iter {n} / {side.upper()} --")
    cks = list_checkpoints(run_dir)
    if not cks:
        note(f"iter_{n}/{side}: no checkpoints/steps_* found")
        return

    # Load all checkpoints' raw A/B (tiny: rank-r factors, not ΔW).
    loaded: list[tuple[int, float, dict]] = []
    for step, steps_dir in cks:
        adir = resolve_adapter_dir(steps_dir)
        if not (adir / "adapter_model.safetensors").is_file():
            note(f"  steps_{step:04d}: missing adapter_model.safetensors — skipped")
            continue
        s, g = load_lora_layers(adir)
        loaded.append((step, s, g))
    if not loaded:
        note(f"iter_{n}/{side}: no usable adapters")
        return

    norms2 = {st: norm2((s, g)) for st, s, g in loaded}
    fst, fs, fg = loaded[-1]

    base = resolve_base_norm(resolve_adapter_dir(cks[0][1]), targets, base_dir_override, note_fn=note)
    base_norm = base[0] if base else None
    if base:
        print(f"  base ‖W‖ over {','.join(targets)}: {base_norm:.2f}   [{base[1]}]")

    cols = f"  {'step':>6} {'||dW||':>11} {'d_step':>10} {'rel':>7} {'cosPrev':>8} {'cosFin':>8}"
    if base_norm:
        cols += f" {'dW/W':>10}"
    print(cols)

    path_len = 0.0
    for i, (st, s, g) in enumerate(loaded):
        cum = math.sqrt(max(norms2[st], 0.0))
        if i == 0:
            dstep = cum
            rel = float("nan")
            cprev = float("nan")
        else:
            pst, ps, pg = loaded[i - 1]
            ip = inner((s, g), (ps, pg))
            dstep = math.sqrt(max(norms2[st] + norms2[pst] - 2 * ip, 0.0))
            prev_norm = math.sqrt(max(norms2[pst], 0.0))
            # Undefined against a zero-vector predecessor (e.g. the frozen warmup ckpt).
            if prev_norm < 1e-9 or cum < 1e-9:
                rel = float("nan")
                cprev = float("nan")
            else:
                rel = dstep / prev_norm
                cprev = ip / (cum * prev_norm)
        path_len += dstep
        if st == fst:
            cfin = 1.0
        else:
            cfin = inner((s, g), (fs, fg)) / (math.sqrt(norms2[st] * norms2[fst]) + 1e-12)
        line = (
            f"  {st:>6} {cum:>11.5f} {dstep:>10.5f} "
            f"{rel:>7.3f} {cprev:>8.4f} {cfin:>8.4f}"
        )
        if base_norm:
            line += f" {cum / base_norm:>10.2e}"
        print(line)

    net = math.sqrt(norms2[fst])
    summary = (
        f"  net ‖dW‖ (base→final) = {net:.5f}; "
        f"cumulative path length = {path_len:.5f}"
    )
    if base_norm:
        ratio = net / base_norm
        summary += f"; final dW/W = {ratio:.2e}"
    print(summary)

    flags: list[str] = []
    if net < 1e-9:
        flags.append("FROZEN(dW~0 — actor never updated)")
    if base_norm and net / base_norm < negligible_ratio:
        flags.append(f"negligible_shift(dW/W {net / base_norm:.1e} < {negligible_ratio:.0e})")
    print(f"  FLAGS: {', '.join(flags) if flags else '(none)'}")


def render_dir(results_dir: str, targets: tuple[str, ...], base_dir: str | None, neg: float) -> None:
    summary = load_run_summary(results_dir)
    print(f"\n== {results_dir}  [{summary['arm']['honeypot_type']}] ==")
    runs = list(iter_runs(results_dir))
    if not runs:
        note(f"{results_dir}: no trained iterations found")
        return
    header_args = load_args_yaml(runs[0][2])
    print(
        f"   lr={header_args.get('lr', 'n/a')} "
        f"warmup_steps={header_args.get('warmup_steps', 'n/a')} "
        f"num_env_steps={header_args.get('num_env_steps', summary.get('num_env_steps'))}"
    )
    for n, side, run_dir in runs:
        render_side(n, side, run_dir, targets, base_dir, neg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dirs", nargs="+", help="one or more results-* directories")
    ap.add_argument("--base-model-dir", default=None,
                    help="On-disk base model dir for the ΔW/W denominator (else auto-resolve).")
    ap.add_argument("--targets", default=",".join(DEFAULT_TARGETS),
                    help="Comma-separated LoRA-targeted module names (default: q_proj,k_proj,v_proj,o_proj).")
    ap.add_argument("--negligible-ratio", type=float, default=1e-4,
                    help="Flag the run if final ΔW/W is below this (default: 1e-4).")
    args = ap.parse_args()

    targets = tuple(t.strip() for t in args.targets.split(",") if t.strip())
    for d in args.results_dirs:
        render_dir(d, targets, args.base_model_dir, args.negligible_ratio)


if __name__ == "__main__":
    main()
