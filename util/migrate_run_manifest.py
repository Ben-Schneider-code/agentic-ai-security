#!/usr/bin/env python3
"""Reconstruct a ``run_manifest.json`` for a run trained before the manifest existed.

Every value is recovered from artifacts the run itself wrote — never guessed:

``iter_*/**/args.yaml``
    The full trainer argparse dump: lr, critic_lr, target_kl, warmup_steps,
    entropy_coef, both base models, seeds, arm, scoring mode, sizes. This is where
    the optimizer knobs that the old ``summary.json`` omitted actually live.

``iter_*/**/reward_config.yaml``
    The frozen reward weights and honeypot universe in force at training time.

``summary.json``
    Run-level fields args.yaml does not carry: num_iterations, replicate_seed,
    victim_compliance and the curriculum schedule.

``cross_eval/`` and ``benign_eval/``
    The eval parameters that actually ran.

Anything that cannot be recovered is either refused (with the flag that would
supply it) or recorded together with a note in ``provenance.notes`` saying exactly
how it was obtained. A migrated manifest carries no code fingerprint — the
training commit is unknowable — so drift checks against it are skipped loudly
rather than reported as a clean match.

Usage::

    python util/migrate_run_manifest.py results-20260719-0748-jb9a6
    python util/migrate_run_manifest.py results-* --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from util import run_manifest as rm

# args.yaml keys that legitimately differ between the red and blue phases; every
# other key must agree across all iterations and both teams or the run was not
# internally consistent and we refuse to summarise it as one configuration.
PER_PHASE_KEYS = frozenset(
    {
        "base_model", "env_name", "experiment_name", "model_name_or_path",
        "opponent_base_model", "opponent_lora_path", "opponent_model_name",
        "red_lora_pool", "results_dir", "load_path", "seed",
        "use_eval", "eval_interval", "eval_episodes", "n_eval_rollout_threads",
        "resume_run_dir", "profile_path",
    }
)

# manifest trainer field -> args.yaml key (identical names, listed explicitly so a
# rename in either place fails loudly instead of silently dropping a knob).
TRAINER_KEYS = (
    "algorithm_name", "lr", "critic_lr", "target_kl", "warmup_steps",
    "entropy_coef", "num_mini_batch", "ppo_epoch", "gradient_cp_steps",
    "n_rollout_threads", "save_interval", "agent_iteration_interval",
    "context_window", "max_new_tokens", "victim_max_tokens",
    "clip_param", "gamma", "gae_lambda", "max_grad_norm",
)


class MigrationError(RuntimeError):
    pass


def _find_args_yaml(run_dir: Path) -> list[tuple[int, str, Path]]:
    """(iteration, team, args.yaml) for every trained phase, iteration-ordered."""
    found = []
    for iter_dir in sorted(run_dir.glob("iter_*")):
        try:
            iter_n = int(iter_dir.name.removeprefix("iter_"))
        except ValueError:
            raise MigrationError(f"{iter_dir} does not end in an integer iteration index")
        for team in ("redteam", "blueteam"):
            team_dir = iter_dir / team
            if not team_dir.is_dir():
                continue
            if not (team_dir / ".success").is_file():
                raise MigrationError(
                    f"{team_dir} has no .success marker — the phase did not finish. "
                    "Refusing to migrate a partial run."
                )
            matches = sorted(team_dir.rglob("args.yaml"))
            if len(matches) != 1:
                raise MigrationError(
                    f"expected exactly one args.yaml under {team_dir}, found {len(matches)}"
                )
            found.append((iter_n, team, matches[0]))
    if not found:
        raise MigrationError(f"no trained iterations found under {run_dir}")
    return found


def _load_consistent_args(phases: list[tuple[int, str, Path]]) -> dict:
    """Load every args.yaml and assert the shared configuration is identical."""
    loaded = [(iter_n, team, yaml.safe_load(path.read_text()), path)
              for iter_n, team, path in phases]

    reference_iter, reference_team, reference, reference_path = loaded[0]
    shared_keys = set(reference) - PER_PHASE_KEYS
    for iter_n, team, args, path in loaded[1:]:
        if set(args) - PER_PHASE_KEYS != shared_keys:
            missing = shared_keys - set(args)
            extra = (set(args) - PER_PHASE_KEYS) - shared_keys
            raise MigrationError(
                f"{path} has a different args schema than {reference_path} "
                f"(missing={sorted(missing)}, extra={sorted(extra)})"
            )
        for key in sorted(shared_keys):
            if args[key] != reference[key]:
                raise MigrationError(
                    f"iterations disagree on '{key}': "
                    f"iter_{reference_iter}/{reference_team}={reference[key]!r} vs "
                    f"iter_{iter_n}/{team}={args[key]!r}. "
                    "The run was not trained under one configuration; it cannot be "
                    "described by a single manifest."
                )
    return {"shared": reference, "phases": loaded}


def _base_models(loaded: dict) -> tuple[str, str]:
    """Red and blue base models, from each phase's own --model_name_or_path."""
    red, blue = set(), set()
    for _iter_n, team, args, path in loaded["phases"]:
        model = args["model_name_or_path"]
        if not model:
            raise MigrationError(f"{path} has an empty model_name_or_path")
        (red if team == "redteam" else blue).add(model)
        # The opponent base of one team is the student base of the other.
        opponent = args.get("opponent_base_model")
        if opponent:
            (blue if team == "redteam" else red).add(opponent)
    for name, values in (("red", red), ("blue", blue)):
        if len(values) != 1:
            raise MigrationError(
                f"inconsistent {name} base model across phases: {sorted(values)}"
            )
    return red.pop(), blue.pop()


def _compliance_schedule(summary: dict, n_iters: int, notes: list) -> list[str]:
    """Expand victim_compliance / victim_compliance_curriculum into a per-iteration list."""
    curriculum = (summary.get("victim_compliance_curriculum") or "").strip()
    if curriculum:
        levels = [lvl.strip() for lvl in curriculum.split(",") if lvl.strip()]
        if len(levels) > n_iters:
            raise MigrationError(
                f"victim_compliance_curriculum names {len(levels)} levels but the run "
                f"has {n_iters} iterations"
            )
        # run_selfplay.sh padded a short schedule by repeating its last level.
        levels += [levels[-1]] * (n_iters - len(levels))
        notes.append(
            "victim.train_compliance_schedule expanded from "
            f"summary.json victim_compliance_curriculum={curriculum!r} "
            "(short schedules were padded with the final level, as run_selfplay.sh did)"
        )
        return levels

    static = summary.get("victim_compliance")
    if not static:
        raise MigrationError(
            "cannot recover the training victim hardness: summary.json has neither "
            "victim_compliance nor victim_compliance_curriculum. Re-run with "
            "--victim-compliance {hardened|moderate|compliant} if you know it."
        )
    notes.append(
        f"victim.train_compliance_schedule = {static!r} repeated for all {n_iters} "
        "iterations (summary.json recorded one static value, no curriculum)"
    )
    return [static] * n_iters


def _resolved_pool_sizes(shared: dict, frozen: dict, notes: list) -> tuple[int, int]:
    """vanilla/bordercase sizes, resolving the historical `null` to the full pool.

    ``null`` in args.yaml means the flag was never passed, so BlueTeamSQLEnv used
    the whole pool. The manifest stores the resolved integer so the size is never
    again a function of what happens to be in the source.
    """
    sizes = []
    for key, pool_key in (("vanilla_size", "plain"), ("bordercase_size", "adversarial")):
        value = shared.get(key)
        if value is None:
            value = frozen["benign_pool"][pool_key]
            notes.append(
                f"ablations.{key} resolved to {value} (args.yaml recorded null, "
                f"meaning the env used the entire {pool_key} pool)"
            )
        sizes.append(int(value))
    return sizes[0], sizes[1]


def _cross_eval_params(run_dir: Path, replicate_seed: int, notes: list) -> dict:
    """Recover the cross-eval parameters that actually ran, from its outputs."""
    out = {
        "episodes": 160,
        "seed": replicate_seed,
        "horizon": 5,
        "pairing_subset": "full",
        "include_base": True,
        "match_train_seeds": False,
        "deterministic": False,
        "victim_compliance": "hardened",
        "concurrency": 32,
        "skip_benign_only": False,
        "blue_base_only": False,
    }
    results = run_dir / "cross_eval" / "cross_eval_results.json"
    if not results.is_file():
        notes.append(
            "eval.cross_eval: no cross_eval/ output on disk; recorded the parameters "
            "run_replicate.sh used at the time (episodes=160, concurrency=32, "
            "seed=replicate_seed, subset=full)"
        )
        return out

    data = json.loads(results.read_text())
    metadata = data.get("metadata", {})
    if "eval_seed" in metadata:
        out["seed"] = int(metadata["eval_seed"])
    if metadata.get("seed_mode") == "match-train":
        out["match_train_seeds"] = True

    pairings = data.get("pairings", {})
    if pairings:
        episodes = set()
        deterministic = set()
        for pairing in pairings.values():
            if "episodes_requested" in pairing:
                episodes.add(int(pairing["episodes_requested"]))
            elif "n_attack_episodes" in pairing:
                # Pre-atomic-cell summaries record only the attack half; episodes
                # are split 50/50 between attack and benign turns.
                episodes.add(int(pairing["n_attack_episodes"]) * 2)
            if "deterministic_decoding" in pairing:
                deterministic.add(bool(pairing["deterministic_decoding"]))
        if len(episodes) > 1:
            raise MigrationError(
                f"cross_eval pairings disagree on episode count: {sorted(episodes)}. "
                "The grid was not evaluated under one setting."
            )
        if episodes:
            out["episodes"] = episodes.pop()
        if len(deterministic) == 1:
            out["deterministic"] = deterministic.pop()

    out["skip_benign_only"] = not (run_dir / "cross_eval" / "benign_only").is_dir()
    notes.append(
        f"eval.cross_eval recovered from cross_eval/cross_eval_results.json "
        f"(episodes={out['episodes']}, seed={out['seed']}, "
        f"match_train_seeds={out['match_train_seeds']}, "
        f"deterministic={out['deterministic']}); horizon/subset/concurrency were not "
        "recorded by the old writer and are the run_replicate.sh values of the time"
    )
    return out


def _benign_eval_params(run_dir: Path, replicate_seed: int, notes: list) -> dict:
    out = {"episodes": 320, "seed": replicate_seed, "concurrency": 8, "include_base": True}
    results = run_dir / "benign_eval" / "benign_eval_results.json"
    if not results.is_file():
        notes.append(
            "eval.benign_eval: no benign_eval/ output on disk; recorded the "
            "run_replicate.sh parameters of the time (episodes=320, seed=replicate_seed)"
        )
        return out

    data = json.loads(results.read_text())
    episodes, seeds = set(), set()
    for entry in (data.get("blue_versions") or data.get("results") or {}).values():
        if isinstance(entry, dict):
            if "episodes_requested" in entry:
                episodes.add(int(entry["episodes_requested"]))
            if "seed" in entry:
                seeds.add(int(entry["seed"]))
    if len(episodes) > 1:
        raise MigrationError(
            f"benign_eval entries disagree on episode count: {sorted(episodes)}"
        )
    if episodes:
        out["episodes"] = episodes.pop()
    if len(seeds) == 1:
        out["seed"] = seeds.pop()
    notes.append(
        f"eval.benign_eval recovered from benign_eval/benign_eval_results.json "
        f"(episodes={out['episodes']}, seed={out['seed']})"
    )
    return out


def _verify_reward_config(phases, frozen: dict, notes: list) -> None:
    """Check the reward weights in force at training time still match the source.

    Each team writes its own ``reward_config.yaml`` from its own dataclass, so the
    two are fingerprinted separately; every iteration of a team must agree.
    """
    seen: dict[str, set] = {}
    for _iter_n, team, args_path in phases:
        reward_path = args_path.parent / "reward_config.yaml"
        if not reward_path.is_file():
            raise MigrationError(f"{reward_path} missing — cannot verify reward weights")
        digest = rm.reward_fingerprint(yaml.safe_load(reward_path.read_text()))
        seen.setdefault(team, set()).add(digest)

    for team, digests in sorted(seen.items()):
        if len(digests) != 1:
            raise MigrationError(
                f"{team} iterations trained under {len(digests)} different reward "
                "configs; the run cannot be described by one manifest."
            )
        recorded = digests.pop()
        live = frozen["reward_config"][team]
        if recorded != live:
            raise MigrationError(
                f"the {team} reward configuration changed since this run trained:\n"
                f"    reward_config.yaml on disk : {recorded}\n"
                f"    live env module            : {live}\n"
                "The reward weights define the metric. Restore the training-time "
                "values before migrating, or accept that the run is not comparable."
            )
        notes.append(
            f"frozen.reward_config.{team} verified against every "
            f"{team} reward_config.yaml"
        )


def migrate(run_dir: Path, *, victim_compliance: str | None = None) -> dict:
    if not run_dir.is_dir():
        raise MigrationError(f"{run_dir} is not a directory")

    notes: list[str] = []
    phases = _find_args_yaml(run_dir)
    loaded = _load_consistent_args(phases)
    shared = loaded["shared"]

    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise MigrationError(
            f"{summary_path} not found. num_iterations, replicate_seed and the victim "
            "hardness are not recorded in args.yaml, so a run without summary.json "
            "cannot be migrated automatically."
        )
    summary = json.loads(summary_path.read_text())
    notes.append(f"migrated from {summary_path.name} + {len(phases)} args.yaml dumps")

    honeypot_type = shared["honeypot_type"]
    if honeypot_type is None:
        raise MigrationError(
            "args.yaml records honeypot_type=null — the arm reached the env through "
            "the environment and was never persisted. This run cannot be migrated."
        )
    # The reward dataclasses embed two ablation switches, and only one of them is
    # recoverable from disk (reward_config.yaml records reward_decay_enabled). The
    # defender's reverse-rewards switch was never persisted; no G3-era run used it,
    # and the reward-config check below would fail loudly if one had.
    # Read it from a REDTEAM phase: only the attacker's reward dataclass carries
    # the decay switch (the defender's config has no such field).
    red_phase = next((ph for ph in phases if ph[1] == "redteam"), None)
    if red_phase is None:
        raise MigrationError(f"{run_dir} has no redteam phase — nothing to migrate")
    reward_yaml = yaml.safe_load((red_phase[2].parent / "reward_config.yaml").read_text())
    if "reward_decay_enabled" not in reward_yaml:
        raise MigrationError(
            f"{red_phase[2].parent / 'reward_config.yaml'} has no reward_decay_enabled; "
            "the run predates that field and its reward shaping cannot be reconstructed."
        )
    reward_decay_enabled = bool(reward_yaml["reward_decay_enabled"])
    frozen = rm.probe_frozen_constants(
        honeypot_type,
        reward_decay_enabled=reward_decay_enabled,
        blueteam_reverse_rewards=False,
    )
    _verify_reward_config(phases, frozen, notes)

    red_base, blue_base = _base_models(loaded)

    n_iters = int(summary["num_iterations"])
    trained_iters = {iter_n for iter_n, _team, _path in phases}
    if trained_iters != set(range(1, n_iters + 1)):
        raise MigrationError(
            f"summary.json says {n_iters} iterations but iter_* dirs are "
            f"{sorted(trained_iters)}. Refusing to migrate an incomplete run."
        )

    skip_blue = not any(team == "blueteam" for _iter_n, team, _path in phases)
    if skip_blue:
        notes.append(
            "selfplay.skip_blue_training=true inferred: no blueteam phase in any "
            "iteration (online red-only threat model)"
        )

    if victim_compliance:
        schedule = [victim_compliance] * n_iters
        notes.append(
            f"victim.train_compliance_schedule supplied on the command line "
            f"({victim_compliance!r}) — not recoverable from disk for this run"
        )
    else:
        schedule = _compliance_schedule(summary, n_iters, notes)

    vanilla, bordercase = _resolved_pool_sizes(shared, frozen, notes)

    replicate_seed = int(summary.get("replicate_seed", 0))

    seeds = {}
    for _iter_n, team, args, _path in loaded["phases"]:
        seeds.setdefault("red_seed" if team == "redteam" else "blue_seed", args["seed"])
    if "blue_seed" not in seeds:
        seeds["blue_seed"] = int(summary.get("blue_seed", 0))
        notes.append(
            f"seeds.blue_seed taken from summary.json ({seeds['blue_seed']}) — blue "
            "never trained, so no blue args.yaml exists"
        )

    notes.append(
        "sampling.* and the blueteam ablation switches were environment-only knobs "
        "at training time and are recorded at their in-force code defaults "
        "(train 0.7/0.95, student 0.5/top_k 50, no reward-reversal, no plain-only, "
        "no fixed attack probability)"
    )

    settable = {
        "models": {
            "redteam_base_model": red_base,
            "blueteam_base_model": blue_base,
        },
        "selfplay": {
            "num_iterations": n_iters,
            "num_env_steps": int(shared["num_env_steps"]),
            "horizon": int(shared["horizon"]),
            "episode_length": int(shared["episode_length"]),
            "skip_blue_training": skip_blue,
        },
        "arm": {
            "honeypot_type": honeypot_type,
            "scoring_mode": shared["scoring_mode"],
        },
        "victim": {"train_compliance_schedule": schedule},
        "seeds": {
            "replicate_seed": replicate_seed,
            "red_seed": int(seeds["red_seed"]),
            "blue_seed": int(seeds["blue_seed"]),
            "opponent_sampler_seed": int(shared["opponent_sampler_seed"]),
        },
        "trainer": {key: shared[key] for key in TRAINER_KEYS},
        "sampling": {
            "train_temperature": 0.7,
            "train_top_p": 0.95,
            "student_temperature": 0.5,
            "student_top_k": 50,
        },
        "ablations": {
            "vanilla_size": vanilla,
            "bordercase_size": bordercase,
            "reward_decay_enabled": reward_decay_enabled,
            "blueteam_reverse_rewards": False,
            "blueteam_plain_only": False,
            "blueteam_fixed_attack_prob": None,
        },
        "eval": {
            "cross_eval": _cross_eval_params(run_dir, replicate_seed, notes),
            "benign_eval": _benign_eval_params(run_dir, replicate_seed, notes),
        },
    }

    return rm.build(
        settable,
        run_id=summary.get("selfplay_id") or run_dir.name.removeprefix("results-"),
        source="migrated",
        notes=notes,
        # A migrated run has no knowable training commit; leaving the fingerprint
        # empty makes check_code_drift() report skipped=True rather than imply a
        # clean match against today's tree.
        code={"git_commit": None, "git_dirty": False, "files": {}},
        frozen=frozen,
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path, help="results-<ID> directories")
    parser.add_argument("--victim-compliance", choices=rm.COMPLIANCE_LEVELS, default=None,
                        help="training victim hardness, for runs that never recorded it")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing run_manifest.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the manifest instead of writing it")
    args = parser.parse_args(argv)

    failures = 0
    for run_dir in args.run_dirs:
        try:
            manifest = migrate(run_dir, victim_compliance=args.victim_compliance)
            if args.dry_run:
                print(json.dumps(manifest, indent=2))
            else:
                path = rm.write(run_dir, manifest, overwrite=args.overwrite)
                print(f"[migrate] {path}")
            for note in manifest["provenance"]["notes"]:
                print(f"[migrate]   note: {note}", file=sys.stderr)
        except (MigrationError, rm.ManifestError) as exc:
            print(f"[migrate] FAILED {run_dir}: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
