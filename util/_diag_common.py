"""Shared boilerplate for the self-play training/eval diagnostic scripts.

These scripts share the same per-results-dir setup:
  - train_outcome_diagnostics.py
  - train_optimization_diagnostics.py

This module fills the gaps not covered by ``plotting/_data.py`` / ``util/metrics.py``:
fail-fast config loading, exporting ``HONEYPOT_TYPE`` before any cross-eval load, and
the iter -> run_dir discovery dance. It does NOT reimplement any metric or loader that
already lives in those modules.

Import requirement: the importing script must put the repo root on ``sys.path`` BEFORE
``from util._diag_common import ...`` (this module imports ``plotting._data`` at load).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

from util import run_manifest
from plotting._data import discover_iterations, find_run_dir

# Honeypot universe sizes per arm (col=34 columns, row=30 owner ids, rowcol=64).
# Re-exported from util.run_manifest, which owns the single definition — there used
# to be four copies of this map across util/ and plotting/ with different fallback
# behaviour, and one of them labelled a `col` run's universe as 64.
HONEYPOT_UNIVERSE = run_manifest.HONEYPOT_UNIVERSE


def note(msg: str) -> None:
    """Emit a diagnostic note to stderr (keeps stdout tables clean)."""
    print(f"[diag] {msg}", file=sys.stderr)


def load_run_summary(results_dir: str | Path) -> dict:
    """Load the run manifest; fail fast with no silent defaults.

    Kept under its historical name because the diagnostics call it that. Returns
    the manifest, whose ``arm``/``selfplay``/``trainer`` sections replace the flat
    keys the old ``summary.json`` carried.
    """
    try:
        return run_manifest.load(results_dir)
    except run_manifest.ManifestError as exc:
        raise SystemExit(f"FATAL: {exc}") from exc


def resolve_honeypot_universe(results_dir: str | Path) -> tuple[int, str]:
    """``(universe_size, arm)`` for a run, from its manifest. Never guesses.

    The single resolver for the plotting layer. Its three predecessors each read
    ``summary.json`` directly and disagreed on what to do when the arm was
    unreadable: one defaulted the universe to 64 (mislabelling every `col` run),
    one to a module constant, one to the observed honeypot count.
    """
    manifest = load_run_summary(results_dir)
    arm = manifest["arm"]["honeypot_type"]
    return manifest["frozen"]["honeypot_universe"], arm


def iter_runs(results_dir: str | Path) -> Iterator[tuple[int, str, Path]]:
    """Yield ``(iter_n, side, run_dir)`` for each trained team in a results dir.

    Wraps ``discover_iterations`` + ``find_run_dir``. Team dirs missing their
    ``.success`` marker come back as None from discover_iterations and are skipped;
    a team dir present but lacking ``training_state.json`` (find_run_dir -> None) is
    skipped with a note. ``side`` is "red" or "blue".
    """
    for it in discover_iterations(str(results_dir)):
        n = it["iter"]
        for side, key in (("red", "red_dir"), ("blue", "blue_dir")):
            team_dir = it[key]
            if team_dir is None:
                continue
            run_dir = find_run_dir(team_dir)
            if run_dir is None:
                note(f"iter_{n}/{side}team: no training_state.json — skipping side")
                continue
            yield n, side, run_dir
