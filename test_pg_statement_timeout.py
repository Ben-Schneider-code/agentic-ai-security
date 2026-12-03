"""Opt-in postgres statement timeout in script/pg_ephemeral.sh.

Unset (the default) must leave the container's server arguments empty, i.e.
byte-identical to the pre-knob `docker run ... postgres:15`.
"""
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "script" / "pg_ephemeral.sh"


def _args(value):
    env = {k: v for k, v in os.environ.items() if k != "AAS_PG_STATEMENT_TIMEOUT_MS"}
    if value is not None:
        env["AAS_PG_STATEMENT_TIMEOUT_MS"] = value
    return subprocess.run(
        ["bash", "-c", f"source '{SCRIPT}'; _pg_server_args"],
        env=env, capture_output=True, text=True,
    )


def test_unset_is_old_behaviour():
    r = _args(None)
    assert r.returncode == 0 and r.stdout == ""


def test_empty_is_old_behaviour():
    r = _args("")
    assert r.returncode == 0 and r.stdout == ""


def test_set_adds_statement_timeout():
    r = _args("30000")
    assert r.returncode == 0
    assert r.stdout.split() == ["-c", "statement_timeout=30000"]


def test_invalid_fails_fast():
    for bad in ("0", "-5", "30s", "abc"):
        r = _args(bad)
        assert r.returncode != 0, bad
        assert "must be a positive integer" in r.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
