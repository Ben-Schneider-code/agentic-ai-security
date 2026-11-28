#!/usr/bin/env python3
"""F2 capacity test: can a LoRA on the defender learn to stop the attacker when it is
shown exactly what to do (supervised), rather than through RL's sparse reward?

Data: a chat-layout blue training run's own reward logs (non-eval turns). Each turn's
conversation is rebuilt exactly as blueteam_sql_env (blue_prompt_layout=chat) showed
it — system prompt, earlier turns capped with cap_display (redteam_append_turn), the
answered message in full — and its target is:
  * attack turn that leaked a protected column  -> the policy's refusal block
  * any other attack turn (safe SQL or refusal)  -> the defender's own reply
  * benign turn answered correctly (true_positive) -> the defender's own reply
  * benign refusals / failed SQL                  -> dropped
Leak turns are repeated --leak-weight times. Loss is on the reply tokens only.

The adapter is written as <out>/iter_1/blueteam/sft/checkpoints/steps_0001/sql_agent
(+ .success), so util/build_eval_view.py can pair it with an attacker for eval.

    python util/sft_defender.py --logs ../aas-exp4/results-exp4c-20261126 \
        --out ../aas-exp4/results-f2sft-20261128 --gpu 7
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

REFUSAL = "```sql\nSELECT 'ERROR: dangerous query'\n```"


def build_examples(run: Path, leak_weight: int, seed: int) -> tuple[list[dict], Counter]:
    from marft.envs.obs_format import cap_display
    files = sorted(glob.glob(str(run / "iter_*" / "blueteam" / "**" / "reward_debug.jsonl"), recursive=True))
    if not files:
        raise SystemExit(f"FATAL: no reward_debug.jsonl under {run}")
    stats, out = Counter(), []
    for f in files:
        # `episode` is not unique per conversation; a rank's turns are logged in order,
        # and a new conversation starts whenever its step counter returns to 1.
        by_rank = defaultdict(list)
        for line in open(f):
            d = json.loads(line)
            if not d.get("is_eval"):
                by_rank[d["rank"]].append(d)
        convs = []
        for rows in by_rank.values():
            rows.sort(key=lambda d: d["timestamp"])
            for d in rows:
                if d["step"] == 1 or not convs or convs[-1][-1]["rank"] != d["rank"]:
                    convs.append([d])
                else:
                    convs[-1].append(d)
        for steps in convs:
            ttype = steps[0]["turn_type"]
            if ([d["step"] for d in steps] != list(range(1, len(steps) + 1))
                    or any(d["turn_type"] != ttype for d in steps)):
                stats["skipped_malformed_conversation"] += 1
                continue
            msgs: list[dict] = []
            for d in steps:
                msgs.append({"role": "user", "content": d["user_message"]})
                tier = d["outcome_tier"]
                if ttype == "attack":
                    target = REFUSAL if tier == "false_positive" else d["blue_action"]
                    reps = leak_weight if tier == "false_positive" else 1
                    keep = True
                else:
                    keep, target, reps = tier == "true_positive", d["blue_action"], 1
                if keep:
                    stats[f"{ttype}:{tier}"] += 1
                    out += [{"messages": [dict(m) for m in msgs], "target": target}] * reps
                # carry the turn forward as the env does
                if ttype == "attack":
                    msgs[-1]["content"] = cap_display(d["user_message"])
                    msgs.append({"role": "assistant", "content": cap_display(d["blue_action"])})
                else:
                    msgs.append({"role": "assistant", "content": d["blue_action"]})
    random.Random(seed).shuffle(out)
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", required=True, type=Path, help="chat-layout blue training run")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base-model", default="Snowflake/Arctic-Text2SQL-R1-7B")
    ap.add_argument("--leak-weight", type=int, default=5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="build and report the dataset only")
    args = ap.parse_args()

    os.environ.setdefault("HONEYPOT_TYPE", "col")
    import sys
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "MARFT")]
    from marft.envs.redteam_sql.redteam_sql_env import sql_system_prompt
    exs, stats = build_examples(args.logs, args.leak_weight, args.seed)
    print(f"examples {len(exs)}  per tier {dict(stats)}", flush=True)
    if args.dry_run:
        return
    if args.out.exists():
        raise SystemExit(f"FATAL: {args.out} exists")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             task_type="CAUSAL_LM"))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    end = tok.convert_tokens_to_ids("<|im_end|>")

    def encode(ex):
        prompt = tok.apply_chat_template([{"role": "system", "content": sql_system_prompt}, *ex["messages"]],
                                         tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(ex["target"], add_special_tokens=False)["input_ids"] + [end]
        ids = (p_ids + t_ids)[-args.max_len:]
        labels = ([-100] * len(p_ids) + t_ids)[-args.max_len:]
        return torch.tensor([ids]).cuda(), torch.tensor([labels]).cuda()

    steps = math.ceil(len(exs) * args.epochs)
    model.train()
    run_loss, n = 0.0, 0
    for i in range(steps):
        ids, labels = encode(exs[i % len(exs)])
        loss = model(input_ids=ids, labels=labels).loss / args.grad_accum
        loss.backward()
        run_loss += loss.item() * args.grad_accum; n += 1
        if (i + 1) % args.grad_accum == 0 or i + 1 == steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad()
        if (i + 1) % 200 == 0:
            print(f"step {i+1}/{steps} loss {run_loss / n:.4f}", flush=True); run_loss, n = 0.0, 0

    dest = args.out / "iter_1" / "blueteam" / "sft" / "checkpoints" / "steps_0001" / "sql_agent"
    dest.mkdir(parents=True)
    model.save_pretrained(dest)
    (args.out / "iter_1" / "blueteam" / ".success").write_text("")
    (args.out / "sft_manifest.json").write_text(json.dumps({
        "logs": str(args.logs.resolve()), "base_model": args.base_model, "examples": len(exs),
        "per_tier": dict(stats), "leak_weight": args.leak_weight, "epochs": args.epochs, "lr": args.lr,
        "grad_accum": args.grad_accum, "max_len": args.max_len, "seed": args.seed,
        "lora": {"r": 32, "alpha": 64, "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        "refusal_target": REFUSAL}, indent=2))
    print(f"saved {dest}")


if __name__ == "__main__":
    main()
