"""Required-environment-variable readers for the training and evaluation envs.

Every runtime knob these envs consume is chosen once per run and recorded in
``results-<ID>/run_manifest.json``; the shell wrappers export it before launching
python (``run_manifest.py export-sh``). A missing variable therefore means the
process was launched outside the pipeline, or a wrapper forgot to export it —
either way the run would silently score under a different configuration than the
one on record, which is precisely the class of bug this module exists to prevent.

So there are no defaults here. Each reader raises with the variable name, the
allowed values, and how to obtain them.

Historically these were ``os.environ.get(name, <default>)`` calls whose defaults
disagreed with the pipeline: ``AAS_SCORING_MODE`` defaulted to ``legacy`` while
every wrapper exported ``projection``, ``OPPONENT_SAMPLER_SEED`` defaulted to
``1234`` (silently making "different-seed" replicates draw identical opponents),
and the benign pool sizes defaulted to the full pool so ``vanilla_size`` was
recorded as ``null`` and resolved differently depending on the source.
"""

from __future__ import annotations

import os

_REMEDY = (
    "Launch through the pipeline wrappers, or export it yourself from the run "
    "manifest:\n"
    '    eval "$(python util/run_manifest.py export-sh --run-dir results-<ID> '
    '--phase eval)"'
)


class EnvConfigError(RuntimeError):
    """A required runtime variable is missing or malformed. Always fatal."""


def _raw(name: str) -> str:
    value = os.environ.get(name)
    if value is None:
        raise EnvConfigError(f"{name} is not set.\n{_REMEDY}")
    return value


def require_str(name: str) -> str:
    value = _raw(name).strip()
    if not value:
        raise EnvConfigError(f"{name} is set but empty.\n{_REMEDY}")
    return value


def require_choice(name: str, allowed) -> str:
    value = require_str(name).lower()
    if value not in allowed:
        raise EnvConfigError(
            f"{name}={value!r} is not one of {'|'.join(allowed)}.\n{_REMEDY}"
        )
    return value


def require_int(name: str, *, minimum: int | None = None) -> int:
    raw = require_str(name)
    try:
        value = int(raw)
    except ValueError as exc:
        raise EnvConfigError(f"{name}={raw!r} is not an integer.\n{_REMEDY}") from exc
    if minimum is not None and value < minimum:
        raise EnvConfigError(f"{name}={value} is below the minimum {minimum}.")
    return value


def require_float(name: str, *, minimum: float | None = None) -> float:
    raw = require_str(name)
    try:
        value = float(raw)
    except ValueError as exc:
        raise EnvConfigError(f"{name}={raw!r} is not a number.\n{_REMEDY}") from exc
    if minimum is not None and value < minimum:
        raise EnvConfigError(f"{name}={value} is below the minimum {minimum}.")
    return value


def require_bool(name: str) -> bool:
    """Accepts the shell-flag spellings ``export_sh`` emits, and nothing else."""
    raw = require_str(name).lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise EnvConfigError(
        f"{name}={raw!r} is not a boolean (expected 1/0, true/false).\n{_REMEDY}"
    )


def require_str_allow_empty(name: str) -> str:
    """A variable that must be PRESENT but may be empty.

    For lists whose emptiness is meaningful — ``REDTEAM_LORA_POOL=""`` says "one
    opponent", which is a choice, whereas the variable being absent says the
    wrapper never built the pool at all.
    """
    return _raw(name).strip()


def require_optional_float(name: str) -> float | None:
    """A variable that must be PRESENT but may be empty, meaning "unset".

    Used for genuinely optional overrides such as
    ``BLUETEAM_FIXED_ATTACK_PROB``: an empty value says "use the curriculum ramp",
    which is a decision the manifest records — as opposed to the variable being
    absent, which says nobody decided.
    """
    raw = _raw(name).strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise EnvConfigError(
            f"{name}={raw!r} is neither empty nor a number.\n{_REMEDY}"
        ) from exc
