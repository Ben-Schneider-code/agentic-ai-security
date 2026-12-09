"""Merge frozen outside attackers into a run's red_lora_registry.json (opt-in).

run_selfplay.sh --extra-red-opponent NAME=PATH (repeatable) adds frozen red LoRAs
to blue's opponent pool next to the run's own red_iter_N checkpoints, so the
defender also trains against attackers that did not co-adapt with it. Without
the flag this module is never called and the registry is byte-identical to
before. Outside entries get negative "iter" values and an "ext_" name prefix, so
they never collide with red_iter_N and sort first; re-running the merge is
idempotent (run_selfplay calls it after every registry rebuild or append).

    python util/red_registry_extras.py REGISTRY.json NAME=PATH [NAME=PATH ...]
"""
from __future__ import annotations

import json
import os
import sys


def parse(specs: list[str]) -> list[dict]:
    out, seen = [], set()
    for i, spec in enumerate(specs, start=1):
        if "=" not in spec:
            raise SystemExit(f"FATAL: --extra-red-opponent wants NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        name = name.strip()
        if not name or not name.replace("_", "").replace("-", "").isalnum():
            raise SystemExit(f"FATAL: bad extra opponent name {name!r}")
        if name in seen:
            raise SystemExit(f"FATAL: duplicate extra opponent name {name!r}")
        seen.add(name)
        if not os.path.isfile(os.path.join(path, "adapter_config.json")):
            raise SystemExit(f"FATAL: extra opponent {name}: no adapter_config.json in {path}")
        out.append({"iter": -i, "name": f"ext_{name}", "path": os.path.realpath(path)})
    return out


def merge(reg_path: str, extras: list[dict]) -> dict:
    data = json.load(open(reg_path)) if os.path.exists(reg_path) else {"entries": []}
    own = [e for e in data.get("entries", []) if not str(e.get("name", "")).startswith("ext_")]
    data["entries"] = sorted(extras + own, key=lambda e: e["iter"])
    with open(reg_path, "w") as f:
        json.dump(data, f, indent=2)
    return data


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        raise SystemExit(__doc__)
    data = merge(argv[0], parse(argv[1:]))
    print(f"[registry] extras merged: {[e['name'] for e in data['entries']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
