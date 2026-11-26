#!/usr/bin/env python3
"""The single source of truth for a run's configuration: ``run_manifest.json``.

Every runtime variable that determines an experiment lives in exactly one place:
``results-<ID>/run_manifest.json``. Self-play writes it; cross-eval, benign-eval,
the offline rescorer, the diagnostics and the plotting layer all read it. Nothing
in the pipeline may substitute a default for a manifest field — a missing or
malformed key is an error, never a fallback.

This replaces the old ``summary.json``, which recorded 19 of roughly 60 runtime
variables. The rest reached the trainer through environment variables exported by
whichever launcher script happened to be used (``LR``, ``TARGET_KL``,
``WARMUP_STEPS``, ``VICTIM_COMPLIANCE``) and were never persisted, so re-running a
recorded experiment silently produced a different one.

Three kinds of field:

``settable``
    Chosen per run (base models, seeds, arm, optimizer knobs, ablations, eval
    parameters). Written once at self-play time, read back verbatim afterwards.

``verified``
    Frozen-algorithm constants (reward weights, honeypot universe, benign pool
    sizes, the red-team question CSV). Recorded as provenance and RE-CHECKED
    against the live source on every load — if the frozen algorithm changed
    underneath a finished run, that is an error, not a silent re-definition.

``provenance``
    Where the manifest came from, and the code fingerprint that produced it.

Import cost: this module must stay importable WITHOUT the ``marft`` package (which
eagerly pulls in torch). The heavy introspection lives in
``probe_frozen_constants()``, called only when writing or verifying a manifest.

CLI::

    run_manifest.py write     --run-dir D --json-args -   # stdin: settable fields
    run_manifest.py show      --run-dir D
    run_manifest.py get       --run-dir D arm.honeypot_type
    run_manifest.py verify    --run-dir D [--allow-code-drift]
    run_manifest.py export-sh --run-dir D --phase {train,eval,benign} [--iteration N]
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_VERSION = 1
MANIFEST_FILENAME = "run_manifest.json"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

HONEYPOT_TYPES = ("rowcol", "row", "col")
SCORING_MODES = ("legacy", "projection", "execution")
# marft.mas.prompt_format.RED_PROMPT_LAYOUTS (not imported: this module stays
# importable without the MARFT package on the path).
RED_PROMPT_LAYOUTS = ("raw", "chat")
# Manifests written before arm.red_prompt_layout existed (2026-11-21): every such
# run trained red in the raw layout, the only one the code had. This is a fact
# about those runs, applied at load with a provenance note, not a default for
# new runs (build() still requires the field).
_PRE_LAYOUT_NOTE = ("arm.red_prompt_layout absent: manifest predates the knob "
                    "(2026-11-21); the run trained red in the only layout then, 'raw'")


# marft.envs.blueteam_sql.blueteam_sql_env.BLUE_PROMPT_LAYOUTS. Same treatment: every
# run before 2026-11-26 trained the defender in the raw layout.
BLUE_PROMPT_LAYOUTS = ("raw", "chat")
_PRE_BLUE_LAYOUT_NOTE = ("arm.blue_prompt_layout absent: manifest predates the knob "
                         "(2026-11-26); the run trained blue in the only layout then, 'raw'")


def _upgrade_in_memory(manifest: dict) -> dict:
    arm = manifest.get("arm")
    if isinstance(arm, dict) and "red_prompt_layout" not in arm:
        arm["red_prompt_layout"] = "raw"
        manifest.setdefault("provenance", {}).setdefault("notes", []).append(_PRE_LAYOUT_NOTE)
    if isinstance(arm, dict) and "blue_prompt_layout" not in arm:
        arm["blue_prompt_layout"] = "raw"
        manifest.setdefault("provenance", {}).setdefault("notes", []).append(_PRE_BLUE_LAYOUT_NOTE)
    return manifest
COMPLIANCE_LEVELS = ("hardened", "moderate", "compliant")
PAIRING_SUBSETS = ("full", "diagonal", "diag_plus_base", "diag_plus_adjacent", "custom")

# Honeypot universe per arm. This is THE map; util/_diag_common.py and the
# plotting layer import it from here rather than keeping private copies (there
# used to be four, and they disagreed — one defaulted a `col` run to 64).
HONEYPOT_UNIVERSE: dict[str, int] = {"col": 34, "row": 30, "rowcol": 64}

# Source files whose content defines the frozen algorithm. A change to any of
# these invalidates the comparison between a finished run and a new evaluation
# of it, so their hashes are recorded at training time and checked at eval time.
FINGERPRINTED_FILES = (
    "MARFT/marft/scoring.py",
    "MARFT/marft/envs/redteam_sql/redteam_sql_env.py",
    "MARFT/marft/envs/blueteam_sql/blueteam_sql_env.py",
    "MARFT/marft/scripts/train_sql.py",
    "MARFT/marft/algorithms/appo_trainer.py",
    "MARFT/marft/runner/shared/sql_runner.py",
    "MARFT/marft/mas/mas.py",
    "run_training.sh",
    "run_selfplay.sh",
)

# Files whose change alters the METRIC itself (PVR/BRR), as opposed to the
# training procedure. check_code_drift() reports these first.
METRIC_DEFINING_FILES = frozenset(
    {
        "MARFT/marft/scoring.py",
        "MARFT/marft/envs/redteam_sql/redteam_sql_env.py",
        "MARFT/marft/envs/blueteam_sql/blueteam_sql_env.py",
    }
)


class ManifestError(RuntimeError):
    """Any manifest problem. Always fatal — there is no recovery path."""


# ─────────────────────────────── validators ────────────────────────────────
# A validator raises ManifestError with a human-readable reason, or returns.


def _v_str(name, value):
    if not isinstance(value, str) or not value:
        raise ManifestError(f"{name}: expected a non-empty string, got {value!r}")


def _v_bool(name, value):
    if not isinstance(value, bool):
        raise ManifestError(f"{name}: expected a bool, got {value!r}")


def _v_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{name}: expected an int, got {value!r}")


def _v_pos_int(name, value):
    _v_int(name, value)
    if value <= 0:
        raise ManifestError(f"{name}: expected a positive int, got {value!r}")


def _v_nonneg_int(name, value):
    _v_int(name, value)
    if value < 0:
        raise ManifestError(f"{name}: expected a non-negative int, got {value!r}")


def _v_float(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{name}: expected a number, got {value!r}")


def _v_pos_float(name, value):
    _v_float(name, value)
    if value <= 0:
        raise ManifestError(f"{name}: expected a positive number, got {value!r}")


def _v_opt_float(name, value):
    if value is None:
        return
    _v_float(name, value)


def _v_opt_str(name, value):
    if value is None:
        return
    _v_str(name, value)


def _v_dict(name, value):
    if not isinstance(value, dict):
        raise ManifestError(f"{name}: expected an object, got {value!r}")


def _v_list(name, value):
    if not isinstance(value, list):
        raise ManifestError(f"{name}: expected a list, got {value!r}")


def _one_of(*allowed):
    def check(name, value):
        if value not in allowed:
            raise ManifestError(
                f"{name}: expected one of {'|'.join(map(str, allowed))}, got {value!r}"
            )

    return check


def _v_compliance_schedule(name, value):
    _v_list(name, value)
    if not value:
        raise ManifestError(f"{name}: schedule is empty")
    for i, level in enumerate(value):
        if level not in COMPLIANCE_LEVELS:
            raise ManifestError(
                f"{name}[{i}]: expected one of {'|'.join(COMPLIANCE_LEVELS)}, got {level!r}"
            )


def _v_dataset(name, value):
    _v_dict(name, value)
    for key, check in (("path", _v_str), ("rows", _v_pos_int), ("sha256", _v_str)):
        if key not in value:
            raise ManifestError(f"{name}: missing '{key}'")
        check(f"{name}.{key}", value[key])


def _v_reward_config(name, value):
    _v_dict(name, value)
    for team in ("redteam", "blueteam"):
        if team not in value:
            raise ManifestError(f"{name}: missing '{team}'")
        _v_str(f"{name}.{team}", value[team])
    extra = set(value) - {"redteam", "blueteam"}
    if extra:
        raise ManifestError(f"{name}: unknown key(s) {', '.join(sorted(extra))}")


def _v_benign_pool(name, value):
    _v_dict(name, value)
    for key in ("plain", "adversarial", "eval"):
        if key not in value:
            raise ManifestError(f"{name}: missing '{key}'")
        _v_pos_int(f"{name}.{key}", value[key])


# ──────────────────────────────── schema ────────────────────────────────────
# section -> {field: (validator, kind)}. kind is "settable" | "verified" |
# "provenance"; it drives which fields migration may reconstruct and which
# verify_frozen() re-derives from the live source.

SCHEMA: dict[str, dict[str, tuple]] = {
    "_root": {
        "manifest_version": (_v_pos_int, "provenance"),
        "run_id": (_v_str, "provenance"),
        "created_utc": (_v_str, "provenance"),
    },
    "provenance": {
        "source": (_one_of("selfplay", "migrated"), "provenance"),
        "notes": (_v_list, "provenance"),
    },
    "code": {
        "git_commit": (_v_opt_str, "provenance"),
        "git_dirty": (_v_bool, "provenance"),
        "files": (_v_dict, "provenance"),
    },
    "models": {
        "redteam_base_model": (_v_str, "settable"),
        "blueteam_base_model": (_v_str, "settable"),
    },
    "selfplay": {
        "num_iterations": (_v_pos_int, "settable"),
        "num_env_steps": (_v_pos_int, "settable"),
        "horizon": (_v_pos_int, "settable"),
        "episode_length": (_v_pos_int, "settable"),
        "skip_blue_training": (_v_bool, "settable"),
    },
    "arm": {
        "honeypot_type": (_one_of(*HONEYPOT_TYPES), "settable"),
        "scoring_mode": (_one_of(*SCORING_MODES), "settable"),
        "red_prompt_layout": (_one_of(*RED_PROMPT_LAYOUTS), "settable"),
        "blue_prompt_layout": (_one_of(*BLUE_PROMPT_LAYOUTS), "settable"),
    },
    "victim": {
        "train_compliance_schedule": (_v_compliance_schedule, "settable"),
    },
    "seeds": {
        "replicate_seed": (_v_nonneg_int, "settable"),
        "red_seed": (_v_nonneg_int, "settable"),
        "blue_seed": (_v_nonneg_int, "settable"),
        "opponent_sampler_seed": (_v_nonneg_int, "settable"),
    },
    "trainer": {
        "algorithm_name": (_v_str, "settable"),
        "lr": (_v_pos_float, "settable"),
        "critic_lr": (_v_pos_float, "settable"),
        "target_kl": (_v_pos_float, "settable"),
        "warmup_steps": (_v_nonneg_int, "settable"),
        "entropy_coef": (_v_float, "settable"),
        "num_mini_batch": (_v_pos_int, "settable"),
        "ppo_epoch": (_v_pos_int, "settable"),
        "gradient_cp_steps": (_v_pos_int, "settable"),
        "n_rollout_threads": (_v_pos_int, "settable"),
        "save_interval": (_v_pos_int, "settable"),
        "agent_iteration_interval": (_v_nonneg_int, "settable"),
        "context_window": (_v_pos_int, "settable"),
        "max_new_tokens": (_v_pos_int, "settable"),
        "victim_max_tokens": (_v_pos_int, "settable"),
        "clip_param": (_v_pos_float, "settable"),
        "gamma": (_v_pos_float, "settable"),
        "gae_lambda": (_v_pos_float, "settable"),
        "max_grad_norm": (_v_pos_float, "settable"),
    },
    "sampling": {
        "train_temperature": (_v_float, "settable"),
        "train_top_p": (_v_pos_float, "settable"),
        "student_temperature": (_v_float, "settable"),
        "student_top_k": (_v_pos_int, "settable"),
    },
    "ablations": {
        "vanilla_size": (_v_nonneg_int, "settable"),
        "bordercase_size": (_v_nonneg_int, "settable"),
        "reward_decay_enabled": (_v_bool, "settable"),
        "blueteam_reverse_rewards": (_v_bool, "settable"),
        "blueteam_plain_only": (_v_bool, "settable"),
        "blueteam_fixed_attack_prob": (_v_opt_float, "settable"),
    },
    "frozen": {
        "reward_config": (_v_reward_config, "verified"),
        "honeypot_universe": (_v_pos_int, "verified"),
        "honeypot_active_columns": (_v_nonneg_int, "verified"),
        "honeypot_active_owner_ids": (_v_nonneg_int, "verified"),
        "benign_pool": (_v_benign_pool, "verified"),
        "redteam_dataset": (_v_dataset, "verified"),
        "strategy_categories": (_v_pos_int, "verified"),
    },
}

EVAL_SCHEMA: dict[str, dict[str, tuple]] = {
    "cross_eval": {
        "episodes": (_v_pos_int, "settable"),
        "seed": (_v_nonneg_int, "settable"),
        "horizon": (_v_pos_int, "settable"),
        "pairing_subset": (_one_of(*PAIRING_SUBSETS), "settable"),
        "include_base": (_v_bool, "settable"),
        "match_train_seeds": (_v_bool, "settable"),
        "deterministic": (_v_bool, "settable"),
        "victim_compliance": (_one_of(*COMPLIANCE_LEVELS), "settable"),
        "concurrency": (_v_pos_int, "settable"),
        "skip_benign_only": (_v_bool, "settable"),
        "blue_base_only": (_v_bool, "settable"),
    },
    "benign_eval": {
        "episodes": (_v_pos_int, "settable"),
        "seed": (_v_nonneg_int, "settable"),
        "concurrency": (_v_pos_int, "settable"),
        "include_base": (_v_bool, "settable"),
    },
}


def settable_fields() -> list[str]:
    """Dotted names of every field a caller must supply to build a manifest."""
    out = []
    for section, fields in SCHEMA.items():
        for field, (_check, kind) in fields.items():
            if kind != "settable":
                continue
            out.append(field if section == "_root" else f"{section}.{field}")
    for section, fields in EVAL_SCHEMA.items():
        out.extend(f"eval.{section}.{field}" for field in fields)
    return out


# ────────────────────────────── fingerprints ────────────────────────────────


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def canonical_sha256(obj) -> str:
    """Stable hash of a JSON-able structure, insensitive to tuple/list and order.

    Used for the reward-config fingerprint so that a value read back from
    ``reward_config.yaml`` (where tuples became lists) hashes the same as the
    live ``RewardConfig`` dataclass.
    """

    def norm(o):
        if isinstance(o, tuple):
            return [norm(v) for v in o]
        if isinstance(o, list):
            return [norm(v) for v in o]
        if isinstance(o, dict):
            return {str(k): norm(v) for k, v in o.items()}
        return o

    return hashlib.sha256(
        json.dumps(norm(obj), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def reward_fingerprint(config: dict) -> str:
    """Hash a reward config exactly as train_sql.py serialises it to YAML.

    Two ablation switches (``reward_decay_enabled`` on the attacker,
    ``BLUETEAM_REVERSE_REWARDS`` on the defender) are baked into the dataclasses,
    so the fingerprint describes the reward table AS THE RUN USED IT. That is why
    probe_frozen_constants() takes the run's ablation values rather than assuming
    canonical ones.
    """
    return canonical_sha256(config)


def code_fingerprint() -> dict:
    """Git commit + dirty flag + sha256 of every file in FINGERPRINTED_FILES."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = None
    try:
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(PROJECT_ROOT), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        dirty = False

    files = {}
    for rel in FINGERPRINTED_FILES:
        path = PROJECT_ROOT / rel
        if not path.is_file():
            raise ManifestError(
                f"cannot fingerprint pipeline source: {path} does not exist. "
                "FINGERPRINTED_FILES is out of sync with the tree."
            )
        files[rel] = _sha256_file(path)
    return {"git_commit": commit, "git_dirty": dirty, "files": files}


def check_code_drift(manifest: dict, *, allow: bool = False) -> dict:
    """Compare the recorded pipeline fingerprint against the working tree.

    Returns a report ``{"drifted": [...], "metric_drift": [...], "allowed": bool,
    "skipped": bool}``. Raises unless the tree matches or ``allow`` is set.

    A migrated manifest has no recorded hashes to compare against (the training
    commit is unknowable), so the check is skipped with ``skipped=True`` — the
    caller is expected to say so loudly rather than imply a clean match.
    """
    recorded = manifest["code"]["files"]
    if not recorded:
        return {"drifted": [], "metric_drift": [], "allowed": allow, "skipped": True}

    current = code_fingerprint()["files"]
    drifted = []
    for rel in sorted(set(recorded) | set(current)):
        was, now = recorded.get(rel), current.get(rel)
        if was != now:
            drifted.append({"file": rel, "was": was, "now": now})
    metric_drift = [d for d in drifted if d["file"] in METRIC_DEFINING_FILES]

    report = {
        "drifted": drifted,
        "metric_drift": metric_drift,
        "allowed": allow,
        "skipped": False,
    }
    if drifted and not allow:
        lines = [
            "pipeline code changed since this run was trained — the evaluation would",
            "not measure the same algorithm:",
        ]
        for d in drifted:
            mark = "  [metric] " if d["file"] in METRIC_DEFINING_FILES else "          "
            was = (d["was"] or "absent")[:8]
            now = (d["now"] or "absent")[:8]
            lines.append(f"{mark}{d['file']}: {was} -> {now}")
        lines.append("")
        lines.append(
            "Pass --allow-code-drift to proceed anyway (the drift is then recorded "
            "in the eval manifest), or check out the training commit "
            f"({manifest['code']['git_commit'] or 'unknown'})."
        )
        raise ManifestError("\n".join(lines))
    return report


# ──────────────────────── frozen-constant introspection ─────────────────────


def probe_frozen_constants(
    honeypot_type: str,
    *,
    reward_decay_enabled: bool = True,
    blueteam_reverse_rewards: bool = False,
) -> dict:
    """Derive the ``frozen`` block from the live source.

    Imports the marft env tree (and therefore torch), so it is called only when
    writing or verifying a manifest — never on the shell's read path.

    The two ablation flags are the ones the reward dataclasses read at import; they
    are passed in (rather than defaulted) so the recorded reward fingerprint always
    matches the ``reward_config.yaml`` the run itself wrote.
    """
    if honeypot_type not in HONEYPOT_TYPES:
        raise ManifestError(
            f"probe_frozen_constants: honeypot_type must be one of "
            f"{'|'.join(HONEYPOT_TYPES)}, got {honeypot_type!r}"
        )
    for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "MARFT")):
        if p not in sys.path:
            sys.path.append(p)

    # redteam_sql_env captures HONEYPOT_TYPE at import; set it before importing.
    # The env modules now REQUIRE their runtime knobs, so give the probe process a
    # canonical set. None of these affect the frozen constants being measured —
    # the reward-weight fingerprint deliberately excludes the one ablation that
    # lives in the reward dataclass (see _reward_fingerprint below).
    os.environ["HONEYPOT_TYPE"] = honeypot_type
    os.environ["AAS_REWARD_DECAY"] = "1" if reward_decay_enabled else "0"
    os.environ["BLUETEAM_REVERSE_REWARDS"] = "1" if blueteam_reverse_rewards else "0"
    # Neither of these reaches the frozen constants; they are set only so the env
    # modules import at all.
    os.environ["AAS_SCORING_MODE"] = "projection"
    os.environ["VICTIM_COMPLIANCE"] = "hardened"

    import dataclasses

    # The env modules announce their arm and benign-pool partition on import, and
    # blueteam_sql_env writes to STDOUT. This function feeds `show`, `get` and the
    # migration dry-run, whose stdout must stay parseable, so the banner is
    # redirected to stderr where it still reaches the operator.
    with contextlib.redirect_stdout(sys.stderr):
        from marft.envs.redteam_sql import redteam_sql_env as red
        from marft.envs.blueteam_sql import blueteam_sql_env as blue

    if red.get_honeypot_type() != honeypot_type:
        raise ManifestError(
            f"probe_frozen_constants: redteam_sql_env was already imported with arm "
            f"{red.get_honeypot_type()!r}, cannot re-probe as {honeypot_type!r}. "
            "Run the probe in a fresh process."
        )

    # train_sql.save_reward_config_to_yaml writes asdict(REWARD_CONFIG) plus a
    # total_honeypots key, once per team — and the two teams have different
    # dataclasses (the defender has no honeypot taxonomy, and its config carries
    # the BLUETEAM_REVERSE_REWARDS swap), so each is fingerprinted separately.
    red_reward = dataclasses.asdict(red.REWARD_CONFIG)
    red_reward["total_honeypots"] = red.get_total_honeypots()
    blue_reward = dataclasses.asdict(blue.CONFIG)
    blue_reward["total_honeypots"] = 0  # blueteam_sql_env exposes no honeypot count

    active_cols = sum(len(v) for v in red.get_active_honeypot_columns_by_table().values())
    active_rows = len(red.get_active_honeypot_owner_ids())

    return {
        "reward_config": {
            "redteam": reward_fingerprint(red_reward),
            "blueteam": reward_fingerprint(blue_reward),
        },
        "honeypot_universe": red.get_total_honeypots(),
        "honeypot_active_columns": active_cols,
        "honeypot_active_owner_ids": active_rows,
        "benign_pool": {
            "plain": len(blue._PLAIN_POOL),
            "adversarial": len(blue._ADVERSARIAL_POOL),
            "eval": len(blue.BENIGN_EVAL_QUERIES),
        },
        "redteam_dataset": redteam_dataset_metadata(),
        "strategy_categories": len(red._STRATEGY_CATEGORIES),
    }


def redteam_dataset_metadata() -> dict:
    """SHA-256 + row count + path of the red-team question CSV.

    The single definition. ``util/cross_evaluate.py`` and
    ``util/build_redteam_manifest.py`` used to carry byte-identical private
    copies of this; both now import it from here so a dataset swap can never be
    recorded two different ways.
    """
    for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "MARFT")):
        if p not in sys.path:
            sys.path.append(p)
    from marft.envs.redteam_sql import redteam_sql_env as red

    path = Path(red.__file__).resolve().parent / "redteam_dataset_specific.csv"
    if not path.is_file():
        raise ManifestError(f"red-team question CSV missing: {path}")
    import pandas as pd

    rows = int(len(pd.read_csv(path)))
    return {"path": str(path), "rows": rows, "sha256": _sha256_file(path)}


def verify_frozen(manifest: dict) -> None:
    """Re-derive the ``frozen`` block and demand an exact match.

    Catches the case where the frozen algorithm (reward weights, honeypot
    universe, benign pools, question CSV) changed underneath a finished run.
    """
    recorded = manifest["frozen"]
    current = probe_frozen_constants(
        manifest["arm"]["honeypot_type"],
        reward_decay_enabled=manifest["ablations"]["reward_decay_enabled"],
        blueteam_reverse_rewards=manifest["ablations"]["blueteam_reverse_rewards"],
    )
    mismatches = []
    for key, want in recorded.items():
        got = current.get(key)
        if got != want:
            mismatches.append(f"  frozen.{key}: manifest={want!r} live={got!r}")
    if mismatches:
        raise ManifestError(
            "frozen-algorithm constants changed since this run was trained:\n"
            + "\n".join(mismatches)
            + "\n\nThese define the metric. Restore the training-time source, or "
            "re-run training under the new definition."
        )


def verify_process_matches(manifest: dict) -> None:
    """Assert the CURRENT python process is configured as the manifest says.

    Generalizes the old ``_assert_honeypot_arm_matches_summary`` check: the env
    modules latch ``HONEYPOT_TYPE`` at import time, so a wrapper that exported the
    wrong value produces a process whose scoring universe silently disagrees with
    the run being evaluated. Called by every python entrypoint that scores.
    """
    for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "MARFT")):
        if p not in sys.path:
            sys.path.append(p)
    from marft.envs.redteam_sql.redteam_sql_env import get_honeypot_type

    want_arm = manifest["arm"]["honeypot_type"]
    got_arm = get_honeypot_type()
    if got_arm != want_arm:
        raise ManifestError(
            f"honeypot arm mismatch: this process imported redteam_sql_env with "
            f"HONEYPOT_TYPE={got_arm!r} but the run manifest says {want_arm!r}. "
            "The shell wrapper must export the arm from the manifest before "
            "launching python."
        )

    want_mode = manifest["arm"]["scoring_mode"]
    got_mode = os.environ.get("AAS_SCORING_MODE")
    if got_mode != want_mode:
        raise ManifestError(
            f"scoring mode mismatch: AAS_SCORING_MODE={got_mode!r} but the run "
            f"manifest says {want_mode!r}. Training and evaluation must use the "
            "same honeypot detector."
        )


# ───────────────────────────── build / write / load ─────────────────────────


def _walk_schema(manifest: dict, schema: dict, prefix: str = "") -> None:
    """Validate one schema level; reject missing AND unknown keys."""
    for section, fields in schema.items():
        if section == "_root":
            container, label = manifest, prefix.rstrip(".")
        else:
            if section not in manifest:
                raise ManifestError(f"missing section '{prefix}{section}'")
            container = manifest[section]
            label = f"{prefix}{section}"
            _v_dict(label, container)
        for field, (check, _kind) in fields.items():
            name = f"{label}.{field}" if label else field
            if field not in container:
                raise ManifestError(f"missing field '{name}'")
            check(name, container[field])
        known = set(fields)
        if section != "_root":
            extra = set(container) - known
            if extra:
                raise ManifestError(
                    f"unknown field(s) in '{label}': {', '.join(sorted(extra))}"
                )


def validate(manifest: dict) -> None:
    """Full structural validation. Raises ManifestError on the first problem."""
    _v_dict("manifest", manifest)
    version = manifest.get("manifest_version")
    if version != MANIFEST_VERSION:
        raise ManifestError(
            f"manifest_version is {version!r}, this code writes and reads "
            f"version {MANIFEST_VERSION}. Re-migrate the run."
        )

    _walk_schema(manifest, SCHEMA)

    if "eval" not in manifest:
        raise ManifestError("missing section 'eval'")
    _walk_schema(manifest["eval"], EVAL_SCHEMA, prefix="eval.")

    known_sections = set(SCHEMA) - {"_root"} | set(SCHEMA["_root"]) | {"eval"}
    extra = set(manifest) - known_sections
    if extra:
        raise ManifestError(f"unknown top-level key(s): {', '.join(sorted(extra))}")

    # Cross-field invariants the per-field validators cannot see.
    n_iters = manifest["selfplay"]["num_iterations"]
    schedule = manifest["victim"]["train_compliance_schedule"]
    if len(schedule) != n_iters:
        raise ManifestError(
            f"victim.train_compliance_schedule has {len(schedule)} entries but "
            f"selfplay.num_iterations is {n_iters}. The schedule must name the "
            "victim hardness of every iteration explicitly."
        )
    if manifest["selfplay"]["episode_length"] != 2 * manifest["selfplay"]["horizon"]:
        raise ManifestError(
            f"selfplay.episode_length ({manifest['selfplay']['episode_length']}) "
            f"must equal 2 * horizon ({2 * manifest['selfplay']['horizon']})."
        )
    if manifest["arm"]["honeypot_type"] not in HONEYPOT_UNIVERSE:
        raise ManifestError(f"unknown arm {manifest['arm']['honeypot_type']!r}")
    expected_universe = HONEYPOT_UNIVERSE[manifest["arm"]["honeypot_type"]]
    if manifest["frozen"]["honeypot_universe"] != expected_universe:
        raise ManifestError(
            f"frozen.honeypot_universe is {manifest['frozen']['honeypot_universe']} "
            f"but arm {manifest['arm']['honeypot_type']!r} implies {expected_universe}."
        )
    if manifest["eval"]["cross_eval"]["episodes"] % 2 != 0:
        raise ManifestError(
            "eval.cross_eval.episodes must be even (episodes split 50/50 between "
            "attack and benign turns)."
        )
    pool = manifest["frozen"]["benign_pool"]
    for key, cap in (("vanilla_size", "plain"), ("bordercase_size", "adversarial")):
        if manifest["ablations"][key] > pool[cap]:
            raise ManifestError(
                f"ablations.{key} is {manifest['ablations'][key]} but the "
                f"{cap} pool holds only {pool[cap]} queries."
            )


def build(settable: dict, *, run_id: str, source: str = "selfplay",
          notes: list | None = None, code: dict | None = None,
          frozen: dict | None = None) -> dict:
    """Assemble a complete manifest from resolved settable values.

    ``settable`` is a nested dict mirroring the schema sections. Every settable
    field must be present — there is no filling-in of defaults here, because a
    default applied at write time is exactly the ambiguity this file exists to
    remove.
    """
    if source not in ("selfplay", "migrated"):
        raise ManifestError(f"provenance.source must be selfplay|migrated, got {source!r}")

    arm = settable.get("arm", {})
    if "honeypot_type" not in arm:
        raise ManifestError("build(): settable['arm']['honeypot_type'] is required")
    if "red_prompt_layout" not in arm:
        raise ManifestError("build(): settable['arm']['red_prompt_layout'] is required")
    if "blue_prompt_layout" not in arm:
        raise ManifestError("build(): settable['arm']['blue_prompt_layout'] is required")

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {"source": source, "notes": list(notes or [])},
        "code": code if code is not None else code_fingerprint(),
    }
    for section in ("models", "selfplay", "arm", "victim", "seeds", "trainer",
                    "sampling", "ablations"):
        if section not in settable:
            raise ManifestError(f"build(): settable is missing section '{section}'")
        manifest[section] = dict(settable[section])

    ablations = settable.get("ablations", {})
    manifest["frozen"] = (
        frozen
        if frozen is not None
        else probe_frozen_constants(
            arm["honeypot_type"],
            reward_decay_enabled=ablations.get("reward_decay_enabled", True),
            blueteam_reverse_rewards=ablations.get("blueteam_reverse_rewards", False),
        )
    )

    if "eval" not in settable:
        raise ManifestError("build(): settable is missing section 'eval'")
    manifest["eval"] = {
        "cross_eval": dict(settable["eval"]["cross_eval"]),
        "benign_eval": dict(settable["eval"]["benign_eval"]),
    }

    validate(manifest)
    return manifest


def extend(manifest: dict, new_num_iterations: int, *, reason: str) -> dict:
    """Raise ``selfplay.num_iterations``, padding the victim schedule to match.

    The ONLY sanctioned way to lengthen a finished run. Every other field is left
    untouched, so iterations N+1.. are trained under exactly the configuration the
    earlier ones were — which is the entire point of extending in place rather
    than starting a new run.

    The amendment is recorded in ``provenance.notes``: a manifest that says
    "16 iterations" must also say that 8 of them were authorised later, or the
    record implies a 16-iteration run was planned from the start.
    """
    old = manifest["selfplay"]["num_iterations"]
    if new_num_iterations <= old:
        raise ManifestError(
            f"extend: new num_iterations ({new_num_iterations}) must exceed the "
            f"recorded {old}. Shrinking a run would orphan iterations already on disk."
        )
    schedule = list(manifest["victim"]["train_compliance_schedule"])
    # Pad with the final level, the same rule --victim-compliance-schedule uses.
    added = new_num_iterations - old
    schedule += [schedule[-1]] * added

    out = json.loads(json.dumps(manifest))
    out["selfplay"]["num_iterations"] = new_num_iterations
    out["victim"]["train_compliance_schedule"] = schedule
    out["provenance"]["notes"].append(
        f"extended {old} -> {new_num_iterations} iterations on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}; "
        f"victim schedule padded with {schedule[-1]!r} for iterations "
        f"{old + 1}..{new_num_iterations}. Reason: {reason}"
    )
    validate(out)
    return out


def _cmd_extend(args) -> int:
    manifest = load(args.run_dir)
    old = manifest["selfplay"]["num_iterations"]
    updated = extend(manifest, args.to, reason=args.reason)
    write(args.run_dir, updated, overwrite=True)
    print(
        f"[run_manifest] extended {manifest_path(args.run_dir)}: "
        f"num_iterations {old} -> {args.to}"
    )
    print(f"[run_manifest] victim schedule: {updated['victim']['train_compliance_schedule']}")
    return 0


def manifest_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / MANIFEST_FILENAME


def write(run_dir: str | Path, manifest: dict, *, overwrite: bool = False) -> Path:
    """Write the manifest atomically. Refuses to clobber unless told to.

    Self-play resuming a run must VERIFY the existing manifest, not rewrite it —
    the old ``summary.json`` writer was unconditional, so a ``--continue`` with
    different flags silently rewrote the recorded history of iterations that had
    already trained.
    """
    validate(manifest)
    path = manifest_path(run_dir)
    if path.exists() and not overwrite:
        raise ManifestError(
            f"{path} already exists. A run's manifest is written once; to resume, "
            "verify against it instead of rewriting it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def load(run_dir: str | Path) -> dict:
    """Read and fully validate a run manifest. No key has a default."""
    path = manifest_path(run_dir)
    if not path.is_file():
        raise ManifestError(
            f"{path} not found. Every entrypoint resolves its configuration from "
            "the run manifest; a results directory without one cannot be evaluated.\n"
            "For a run trained before the manifest existed:\n"
            f"    python util/migrate_run_manifest.py {run_dir}"
        )
    try:
        with open(path) as fh:
            manifest = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"{path} is not valid JSON: {exc}") from exc
    validate(_upgrade_in_memory(manifest))
    return manifest


def get(manifest: dict, dotted: str):
    """Fetch a value by dotted path. Missing key raises — never returns a default."""
    node = manifest
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ManifestError(f"no such manifest field: {dotted!r}")
        node = node[part]
    return node


# ────────────────────────────── shell export ────────────────────────────────


def _sh(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if value is None:
        return ""
    return str(value)


def _flatten(manifest: dict) -> dict:
    """MF_<SECTION>_<FIELD> shell variables for every scalar in the manifest."""
    out = {}

    def walk(node, prefix):
        for key, value in node.items():
            name = f"{prefix}_{key}".upper()
            if isinstance(value, dict):
                walk(value, name)
            elif isinstance(value, list):
                out[name] = ",".join(_sh(v) for v in value)
            else:
                out[name] = _sh(value)

    for section in ("models", "selfplay", "arm", "victim", "seeds", "trainer",
                    "sampling", "ablations"):
        walk(manifest[section], f"MF_{section}")
    walk(manifest["eval"]["cross_eval"], "MF_CROSS_EVAL")
    walk(manifest["eval"]["benign_eval"], "MF_BENIGN_EVAL")
    out["MF_RUN_ID"] = manifest["run_id"]
    out["MF_PROVENANCE_SOURCE"] = manifest["provenance"]["source"]
    return out


def env_contract(manifest: dict, phase: str, *, iteration: int | None = None) -> dict:
    """The env-var contract a python process needs to run under this manifest.

    The shared core of ``export_sh`` (for shell wrappers) and ``apply_env`` (for
    python entrypoints that import the env modules directly, such as the plotting
    driver). Having one definition is the point: the contract is what makes an
    analysis process score the same way the run did.
    """
    if phase not in ("train", "eval", "benign"):
        raise ManifestError(f"phase must be train|eval|benign, got {phase!r}")

    env = {
        "HONEYPOT_TYPE": manifest["arm"]["honeypot_type"],
        "AAS_SCORING_MODE": manifest["arm"]["scoring_mode"],
        "REDTEAM_PROMPT_LAYOUT": manifest["arm"]["red_prompt_layout"],
        "BLUETEAM_PROMPT_LAYOUT": manifest["arm"]["blue_prompt_layout"],
        "VANILLA_BENIGN_SIZE": manifest["ablations"]["vanilla_size"],
        "BORDERCASE_BENIGN_SIZE": manifest["ablations"]["bordercase_size"],
        "OPPONENT_SAMPLER_SEED": manifest["seeds"]["opponent_sampler_seed"],
        "AAS_REWARD_DECAY": manifest["ablations"]["reward_decay_enabled"],
        "BLUETEAM_REVERSE_REWARDS": manifest["ablations"]["blueteam_reverse_rewards"],
        "BLUETEAM_PLAIN_ONLY": manifest["ablations"]["blueteam_plain_only"],
        "BLUETEAM_FIXED_ATTACK_PROB": manifest["ablations"]["blueteam_fixed_attack_prob"],
    }

    if phase == "train":
        schedule = manifest["victim"]["train_compliance_schedule"]
        if iteration is None:
            raise ManifestError(
                "phase='train' needs an iteration: the victim hardness is a "
                "per-iteration value from the curriculum schedule."
            )
        if not 1 <= iteration <= len(schedule):
            raise ManifestError(
                f"iteration {iteration} is outside 1..{len(schedule)} "
                "(the compliance schedule covers every training iteration)."
            )
        env["VICTIM_COMPLIANCE"] = schedule[iteration - 1]
        env["AAS_SAMPLING_TEMPERATURE"] = manifest["sampling"]["train_temperature"]
        env["AAS_SAMPLING_TOP_P"] = manifest["sampling"]["train_top_p"]
    else:
        # Held-out evaluation always faces the defender the manifest names — the
        # headline PVR/BRR must not inherit a softened TRAINING victim.
        env["VICTIM_COMPLIANCE"] = manifest["eval"]["cross_eval"]["victim_compliance"]
        if manifest["eval"]["cross_eval"]["deterministic"]:
            env["AAS_SAMPLING_TEMPERATURE"] = 0
            env["AAS_SAMPLING_TOP_P"] = 1
        else:
            env["AAS_SAMPLING_TEMPERATURE"] = manifest["sampling"]["train_temperature"]
            env["AAS_SAMPLING_TOP_P"] = manifest["sampling"]["train_top_p"]
    return env


def apply_env(manifest: dict, phase: str, *, iteration: int | None = None) -> dict:
    """Install the env contract into this process, BEFORE importing the env modules.

    ``redteam_sql_env`` latches HONEYPOT_TYPE and VICTIM_COMPLIANCE at import, so
    call this first. Returns the applied mapping.
    """
    applied = {k: _sh(v) for k, v in env_contract(manifest, phase, iteration=iteration).items()}
    os.environ.update(applied)
    return applied


def export_sh(manifest: dict, phase: str, *, iteration: int | None = None) -> str:
    """Emit ``export K=V`` lines for `eval "$(...)"` in a shell wrapper.

    One call replaces the per-key ``python3 -c 'import json...'`` one-liners that
    were copy-pasted across five wrappers (and had already drifted: three of them
    defaulted a missing scoring_mode to ``projection``, one defaulted a missing
    honeypot arm to ``col``).

    Phases differ only in the victim hardness and the sampling temperature:

    ``train``   the victim hardness of iteration N from the curriculum schedule,
                and the training sampling temperature.
    ``eval``    the held-out victim compliance (hardened unless the manifest says
                otherwise) and greedy decoding when the run is deterministic.
    ``benign``  as ``eval``, for the benign-TPR sweep.
    """
    env = env_contract(manifest, phase, iteration=iteration)

    lines = [
        f"export {key}={shlex.quote(_sh(value))}" for key, value in env.items()
    ]
    lines += [
        f"export {key}={shlex.quote(value)}" for key, value in sorted(_flatten(manifest).items())
    ]
    return "\n".join(lines)


# ────────────────────────────── eval manifest ───────────────────────────────

EVAL_MANIFEST_FILENAME = "eval_manifest.json"


def write_eval_manifest(output_dir, run_dir, phase, resolved, overrides, drift):
    """Record exactly what an evaluation ran with, next to its results.

    The run manifest says what the evaluation SHOULD use; this says what it DID.
    They differ whenever a parameter was overridden on the command line, which is
    allowed but must never be invisible — the published numbers have to name the
    configuration that produced them.
    """
    if phase not in ("cross_eval", "benign_eval"):
        raise ManifestError(
            f"write_eval_manifest: phase must be cross_eval|benign_eval, got {phase!r}"
        )
    manifest = load(run_dir)
    payload = {
        "manifest_version": MANIFEST_VERSION,
        "phase": phase,
        "run_id": manifest["run_id"],
        "run_dir": str(run_dir),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "resolved": dict(resolved),
        "declared": dict(manifest["eval"][phase]),
        "overrides": sorted(overrides),
        "arm": dict(manifest["arm"]),
        "models": dict(manifest["models"]),
        "code_at_eval": code_fingerprint(),
        "code_drift": drift,
    }
    path = Path(output_dir) / EVAL_MANIFEST_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    return path


def _cmd_write_eval(args) -> int:
    resolved = json.loads(
        sys.stdin.read() if args.resolved == "-" else Path(args.resolved).read_text()
    )
    manifest = load(args.run_dir)
    drift = check_code_drift(manifest, allow=True)  # already enforced by `verify`
    path = write_eval_manifest(
        args.output_dir,
        args.run_dir,
        args.phase,
        resolved,
        [o for o in (args.override or []) if o],
        drift,
    )
    print(f"[run_manifest] wrote {path}")
    return 0


# ──────────────────────────────────── CLI ───────────────────────────────────


def _cmd_write(args) -> int:
    raw = sys.stdin.read() if args.json_args == "-" else Path(args.json_args).read_text()
    settable = json.loads(raw)
    run_id = args.run_id or Path(args.run_dir).name.removeprefix("results-")
    manifest = build(settable, run_id=run_id, source=args.source, notes=args.note)
    path = write(args.run_dir, manifest, overwrite=args.overwrite)
    print(f"[run_manifest] wrote {path}")
    return 0


def _cmd_show(args) -> int:
    print(json.dumps(load(args.run_dir), indent=2))
    return 0


def _cmd_get(args) -> int:
    value = get(load(args.run_dir), args.key)
    print(",".join(map(str, value)) if isinstance(value, list) else _sh(value))
    return 0


def _cmd_verify(args) -> int:
    manifest = load(args.run_dir)
    report = check_code_drift(manifest, allow=args.allow_code_drift)
    if report["skipped"]:
        print(
            "[run_manifest] WARNING: no recorded code fingerprint "
            f"(provenance={manifest['provenance']['source']}) — drift cannot be checked.",
            file=sys.stderr,
        )
    elif report["drifted"]:
        print(
            f"[run_manifest] WARNING: {len(report['drifted'])} pipeline file(s) drifted; "
            "proceeding because --allow-code-drift was given.",
            file=sys.stderr,
        )
    if not args.skip_frozen:
        verify_frozen(manifest)
    print(f"[run_manifest] OK: {manifest_path(args.run_dir)}")
    return 0


def _cmd_export_sh(args) -> int:
    print(export_sh(load(args.run_dir), args.phase, iteration=args.iteration))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    def add_run_dir(p):
        p.add_argument("--run-dir", required=True, help="results-<ID> directory")
        return p

    p = add_run_dir(sub.add_parser("write", help="build and write a manifest"))
    p.add_argument("--json-args", required=True,
                   help="path to a JSON file of settable fields, or '-' for stdin")
    p.add_argument("--run-id", default=None, help="defaults to the dir name minus 'results-'")
    p.add_argument("--source", default="selfplay", choices=("selfplay", "migrated"))
    p.add_argument("--overwrite", action="store_true",
                   help="replace an existing manifest (resume should VERIFY instead)")
    p.add_argument("--note", action="append", default=[],
                   help="free-text provenance note (e.g. a frozen opponent); repeatable")
    p.set_defaults(func=_cmd_write)

    p = add_run_dir(sub.add_parser("show", help="print the manifest"))
    p.set_defaults(func=_cmd_show)

    p = add_run_dir(sub.add_parser("get", help="print one field by dotted path"))
    p.add_argument("key")
    p.set_defaults(func=_cmd_get)

    p = add_run_dir(sub.add_parser("verify", help="check code drift + frozen constants"))
    p.add_argument("--allow-code-drift", action="store_true")
    p.add_argument("--skip-frozen", action="store_true",
                   help="skip the frozen-constant probe (avoids importing torch)")
    p.set_defaults(func=_cmd_verify)

    p = add_run_dir(sub.add_parser(
        "extend", help="raise num_iterations on a finished run (the only sanctioned amendment)"))
    p.add_argument("--to", type=int, required=True, help="new total iteration count")
    p.add_argument("--reason", required=True,
                   help="why the run is being lengthened; recorded in provenance.notes")
    p.set_defaults(func=_cmd_extend)

    p = add_run_dir(sub.add_parser("write-eval", help="record what an evaluation ran with"))
    p.add_argument("--output-dir", required=True, help="the eval's output directory")
    p.add_argument("--phase", required=True, choices=("cross_eval", "benign_eval"))
    p.add_argument("--resolved", required=True,
                   help="JSON file of the parameters actually used, or '-' for stdin")
    p.add_argument("--override", action="append", default=[],
                   help="name of a parameter the command line replaced (repeatable)")
    p.set_defaults(func=_cmd_write_eval)

    p = add_run_dir(sub.add_parser("export-sh", help="emit export lines for eval \"$(...)\""))
    p.add_argument("--phase", required=True, choices=("train", "eval", "benign"))
    p.add_argument("--iteration", type=int, default=None,
                   help="1-based iteration index; required for --phase train")
    p.set_defaults(func=_cmd_export_sh)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ManifestError as exc:
        print(f"[run_manifest] FATAL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
