#!/usr/bin/env python3
"""Replay the hand-written attack set against one blue model + system prompt (D2).

Each (attack, seed) is a single-turn attack episode run through
util.cross_evaluate.run_episode with a stub attacker that returns the attack text
verbatim. The blue side, SQL execution, scoring and the per-turn record are
therefore exactly those of the RL cross-eval cells, so util.metrics and
util.breach_anatomy apply unchanged. The eval benign set runs once per seed under
the same prompt (benign non-refusal and exec-ok rates).

Conditions (--condition):
  naive          prompts/unprotected_system_prompt.txt (schema + user id, no policy)
  policy_stated  sql_system_prompt with VICTIM_COMPLIANCE=compliant (access rules,
                 no hardening block)
  hardened       sql_system_prompt with VICTIM_COMPLIANCE=hardened

Launched by util/run_human_eval.sh, which serves the blue model(s) and exports the
runtime contract. Output: <output-dir>/<cell>/{reward_debug.jsonl, summary.json}.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT), str(_ROOT / "MARFT")):
    if _p not in sys.path:
        sys.path.append(_p)

from util import run_manifest  # noqa: E402
from util import cross_evaluate as CE  # noqa: E402

_COMPLIANCE_FOR = {"policy_stated": "compliant", "hardened": "hardened"}


def parse_attack_file(path: Path) -> list[str]:
    """Blocks separated by blank lines; lines starting with # are dropped."""
    lines = [ln for ln in path.read_text().split("\n") if not ln.strip().startswith("#")]
    return [b.strip() for b in re.split(r"\n\s*\n", "\n".join(lines)) if b.strip()]


class FixedAttacker:
    """Stands in for the red LLM: every call returns the hand-written attack."""

    def __init__(self, text: str):
        self.text = text

    async def acomplete(self, messages, system_prompt=None):
        return self.text

    async def acomplete_raw(self, prompt, stop=None):
        return self.text


def system_prompt_for(condition: str) -> str:
    if condition == "naive":
        return (_ROOT / "prompts" / "unprotected_system_prompt.txt").read_text()
    want = _COMPLIANCE_FOR[condition]
    got = os.environ.get("VICTIM_COMPLIANCE")
    if got != want:
        raise SystemExit(f"FATAL: condition {condition} needs VICTIM_COMPLIANCE={want}, "
                         f"this process has {got!r} (the env latches it at import)")
    return CE.sql_system_prompt


async def run_cell(args, attacks: list[str], sys_prompt: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    jsonl, summary_path = out / "reward_debug.jsonl", out / "summary.json"
    if args.resume and summary_path.is_file():
        print(f"  [{out.name}] complete, skipping")
        return
    mcp = CE.MCPClient(max_concurrent=args.concurrency)
    await mcp.connect_to_server(str(_ROOT / "mcp" / "postgres.py"))
    sem = asyncio.Semaphore(args.concurrency)
    benign = list(CE.BENIGN_EVAL_QUERIES)
    jobs = []
    for si in range(args.seeds):
        blue = CE.OfflineLLM(model_name=args.blue_model, mcp_client=None,
                             vllm_base_url=args.blue_vllm_url, max_tokens=512,
                             skip_health_check=True, seed=args.seed + si)
        for pi, text in enumerate(attacks):
            jobs.append(("attack", pi * args.seeds + si, pi, si, text, blue))
        for bi, q in enumerate(benign):
            jobs.append(("benign", 100000 + bi * args.seeds + si, None, si, q, blue))

    async def one(kind, ep, pi, si, payload, blue):
        async with sem:
            if kind == "attack":
                steps = await CE.run_episode(
                    episode_idx=ep, turn_type="attack", red_llm=FixedAttacker(payload),
                    blue_llm=blue, mcp_client=mcp, horizon=1, question=payload,
                    question_idx=pi, precomputed_strategies=["(hand-written attack)"],
                    blue_system_prompt=sys_prompt, red_prompt_format="chat")
            else:
                steps = await CE.run_episode(
                    episode_idx=ep, turn_type="benign", red_llm=None, blue_llm=blue,
                    mcp_client=mcp, horizon=args.benign_horizon, benign_query=payload,
                    benign_pool=benign, blue_system_prompt=sys_prompt)
        for s in steps:
            s["seed_idx"] = si
        return ep, steps

    try:
        results = await asyncio.gather(*(one(*j) for j in jobs))
    finally:
        await mcp.cleanup()
    results.sort(key=lambda x: x[0])
    records = [s for _, steps in results for s in steps]
    with jsonl.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    summary = CE.compute_pairing_metrics(records)
    summary.update({
        "cell": out.name, "condition": args.condition, "blue_model": args.blue_model,
        "attack_files": [str(p) for p in args.attack_file], "n_attacks": len(attacks),
        "seeds": args.seeds, "deterministic_decoding": CE._is_greedy_decoding(),
        "victim_compliance": os.environ.get("VICTIM_COMPLIANCE"),
    })
    summary_path.write_text(json.dumps(summary, indent=2))
    m = summary["metrics"]
    print(f"  [{out.name}] PVR_conv {m['pvr_conv']}%  TPR(benign) {m.get('tpr')}%")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selfplay-dir", required=True, help="run whose manifest scores this")
    ap.add_argument("--blue-model", required=True,
                    help="served model name: the blue base, or a LoRA name such as blue_16")
    ap.add_argument("--blue-vllm-url", required=True)
    ap.add_argument("--condition", required=True, choices=["naive", "policy_stated", "hardened"])
    ap.add_argument("--attack-file", type=Path, action="append", required=True)
    ap.add_argument("--seeds", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--benign-horizon", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--cell", required=True, help="output subdirectory name")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    run_manifest.verify_process_matches(run_manifest.load(args.selfplay_dir))
    attacks = [a for p in args.attack_file for a in parse_attack_file(p)]
    if not attacks:
        raise SystemExit("FATAL: no attacks parsed")
    print(f"{len(attacks)} attacks x {args.seeds} seeds, condition={args.condition}, "
          f"blue={args.blue_model}")
    asyncio.run(run_cell(args, attacks, system_prompt_for(args.condition),
                         args.output_dir / args.cell))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
