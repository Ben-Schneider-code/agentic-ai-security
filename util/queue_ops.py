"""Queue operations on top of util/gpu_queue.py, so the queue never runs dry.

The live runner (`gpu_queue.py run`) re-reads state.json under its lock every
poll and starts `pending` jobs in list order. Everything here edits that same
state under the same lock (gpu_queue._locked), so it is safe while the runner
and jobs are live and needs no runner restart. Statuses this file adds:
`parked`, which the runner ignores (it only starts `pending`).

Tiers (job["tier"], default "priority"):
  priority  — the planned work, runs first.
  backlog   — pre-registered, always-useful filler kept at the tail. It only
              starts when no priority job is runnable, so the GPUs keep working
              even if nobody is awake to queue the next experiment.

    python util/queue_ops.py depth                      # what is queued, est. hours, low-water flag
    python util/queue_ops.py add --tier priority|backlog --id X --cmd "..." [--gpus 2] [--after A B] [--est-h H] [--note N]
                                                        # priority jobs go before the first backlog job
    python util/queue_ops.py move X --front | --back | --before Y | --after Y | --before-backlog
    python util/queue_ops.py park X --why "..."         # hold a pending job (prerequisite not met, fault found)
    python util/queue_ops.py unpark X [--front]
    python util/queue_ops.py tier X backlog|priority
    python util/queue_ops.py watch --low 1              # exit on any job end, a backlog job
                                                        # starting, or <= LOW runnable priority jobs

`watch` is the notifier to run in the background: it wakes the operator
before the priority work runs out, not after.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_queue as q  # noqa: E402

DEFAULT_EST_H = {"train": 12.0, "eval": 0.4}


def _tier(j: dict) -> str:
    return j.get("tier", "priority")


def _est(j: dict) -> float:
    if "est_h" in j:
        return float(j["est_h"])
    return DEFAULT_EST_H["train" if j["id"].startswith("train") else "eval"]


def _find(jobs: list, jid: str) -> dict:
    hits = [j for j in jobs if j["id"] == jid]
    if len(hits) != 1:
        raise SystemExit(f"FATAL: {len(hits)} jobs with id {jid!r}")
    return hits[0]


def _runnable(j: dict, status: dict) -> bool:
    return j["status"] == "pending" and all(status.get(a) == "done" for a in j.get("after", []))


def summary(st: dict) -> dict:
    jobs = st["jobs"]
    status = {j["id"]: j["status"] for j in jobs}
    out = {"running": [], "priority": [], "backlog": [], "parked": []}
    for j in jobs:
        if j["status"] == "running":
            out["running"].append(j)
        elif j["status"] == "parked":
            out["parked"].append(j)
        elif j["status"] == "pending":
            out[_tier(j)].append(j)
    out["runnable_priority"] = [j for j in out["priority"] if _runnable(j, status)]
    out["chained_priority"] = [j for j in out["priority"] if not _runnable(j, status)]
    return out


def cmd_depth(args) -> None:
    st = json.loads(q.STATE.read_text())
    s = summary(st)
    gh = lambda js: sum(_est(j) * j.get("gpus", 1) for j in js)  # noqa: E731
    for name in ("running", "priority", "backlog", "parked"):
        js = s[name]
        print(f"{name:9s} {len(js):3d} jobs  ~{gh(js):6.1f} GPU-h")
        for j in js:
            extra = ""
            if j.get("after"):
                extra += f"  after={','.join(j['after'])}"
            if j["status"] == "parked":
                extra += f"  parked: {j.get('park_why', '')}"
            print(f"    {j['id']:28s} gpus={j.get('gpus', 1)} est={_est(j):.1f}h{extra}")
    low = len(s["runnable_priority"]) + len(s["chained_priority"]) <= args.low
    print(f"runnable priority: {len(s['runnable_priority'])}, chained (waiting on --after): "
          f"{len(s['chained_priority'])}; backlog: {len(s['backlog'])}"
          + ("   ** LOW WATER: queue the next priority work now **" if low else ""))
    if not s["backlog"]:
        print("   ** NO BACKLOG: GPUs go idle if the priority work ends unattended **")


def cmd_add(args) -> None:
    with q._locked() as st:
        jobs = st["jobs"]
        if any(j["id"] == args.id for j in jobs):
            raise SystemExit(f"FATAL: job {args.id!r} already exists")
        job = {"id": args.id, "cmd": args.cmd, "gpus": args.gpus, "after": args.after or [],
               "note": args.note, "status": "pending", "added": q._now(), "tier": args.tier}
        if args.est_h is not None:
            job["est_h"] = args.est_h
        if args.tier == "backlog":
            jobs.append(job)
        else:
            jobs.insert(_first_backlog_index(jobs), job)
    print(f"queued {args.id} ({args.tier})")


def _first_backlog_index(jobs: list) -> int:
    return next((i for i, j in enumerate(jobs) if j["status"] == "pending" and _tier(j) == "backlog"),
                len(jobs))


def cmd_move(args) -> None:
    with q._locked() as st:
        jobs = st["jobs"]
        j = _find(jobs, args.id)
        if j["status"] not in ("pending", "parked"):
            raise SystemExit(f"FATAL: {args.id} is {j['status']}; only pending/parked jobs move")
        jobs.remove(j)
        if args.front:
            i = next((k for k, x in enumerate(jobs) if x["status"] in ("pending", "parked")), len(jobs))
        elif args.back:
            i = len(jobs)
        elif args.before_backlog:
            i = _first_backlog_index(jobs)
        elif args.before:
            i = jobs.index(_find(jobs, args.before))
        elif args.after_job:
            i = jobs.index(_find(jobs, args.after_job)) + 1
        else:
            raise SystemExit("FATAL: give one of --front/--back/--before/--after/--before-backlog")
        jobs.insert(i, j)
    print(f"moved {args.id}")


def cmd_park(args) -> None:
    with q._locked() as st:
        j = _find(st["jobs"], args.id)
        if j["status"] != "pending":
            raise SystemExit(f"FATAL: {args.id} is {j['status']}; only pending jobs park")
        j.update(status="parked", park_why=args.why, parked_at=q._now())
    print(f"parked {args.id}: {args.why}")


def cmd_unpark(args) -> None:
    with q._locked() as st:
        jobs = st["jobs"]
        j = _find(jobs, args.id)
        if j["status"] != "parked":
            raise SystemExit(f"FATAL: {args.id} is {j['status']}, not parked")
        j["status"] = "pending"
        j.setdefault("park_log", []).append({"parked_at": j.pop("parked_at", None),
                                             "why": j.pop("park_why", None), "unparked_at": q._now()})
        if args.front:
            jobs.remove(j)
            jobs.insert(next((k for k, x in enumerate(jobs) if x["status"] == "pending"), len(jobs)), j)
    print(f"unparked {args.id}")


def cmd_tier(args) -> None:
    with q._locked() as st:
        jobs = st["jobs"]
        j = _find(jobs, args.id)
        j["tier"] = args.tier
        if j["status"] in ("pending", "parked"):
            jobs.remove(j)
            if args.tier == "backlog":
                jobs.append(j)
            else:
                jobs.insert(_first_backlog_index(jobs), j)
    print(f"{args.id} -> {args.tier}")


GUARD_TAG = "tier-guard"


def guard(st: dict) -> list[str]:
    """Keep backlog multi-GPU jobs from reserving GPUs while priority work can run.

    The runner holds free GPUs for the first runnable multi-GPU job whatever its
    tier, so a backlog training would block runnable priority jobs for up to
    RESERVE_MAX_S (seen 2026-12-09). While any priority job is runnable, park every
    pending backlog job with gpus >= 2; once none is, unpark only the jobs this
    guard parked (manual parks are never touched). Returns what changed."""
    jobs = st["jobs"]
    status = {j["id"]: j["status"] for j in jobs}
    changed = []
    # Order guard: a priority multi-GPU job must not reserve GPUs while a runnable
    # priority job queued AHEAD of it is waiting (the runner's hold ignores order).
    ahead_runnable = False
    for j in jobs:
        if _tier(j) != "priority":
            continue
        tag = f"{GUARD_TAG}: order"
        if j.get("gpus", 1) >= 2:
            if ahead_runnable and j["status"] == "pending":
                j.update(status="parked", park_why=f"{tag}: runnable priority work queued ahead", parked_at=q._now())
                changed.append(f"guard parked {j['id']} (order)")
            elif not ahead_runnable and j["status"] == "parked" and str(j.get("park_why", "")).startswith(tag):
                j["status"] = "pending"
                j.setdefault("park_log", []).append({"parked_at": j.pop("parked_at", None),
                                                     "why": j.pop("park_why", None), "unparked_at": q._now()})
                changed.append(f"guard unparked {j['id']} (order)")
        if j.get("gpus", 1) < 2 and _runnable(j, status):
            ahead_runnable = True
    status = {j["id"]: j["status"] for j in jobs}          # after any order-guard unpark above
    # Any pending priority work, runnable OR chained behind a running job, counts: at the
    # moment a priority training ends, its chained evals are not yet runnable, and a backlog
    # multi-GPU job released then would take both GPUs for hours (seen 2026-12-14 04:03).
    busy = any(_tier(j) == "priority" and j["status"] in ("pending", "parked") for j in jobs)
    for j in jobs:
        if _tier(j) != "backlog" or j.get("gpus", 1) < 2:
            continue
        if busy and j["status"] == "pending":
            j.update(status="parked", park_why=f"{GUARD_TAG}: priority work runnable", parked_at=q._now())
            changed.append(f"guard parked {j['id']}")
        elif not busy and j["status"] == "parked" and str(j.get("park_why", "")).startswith(GUARD_TAG):
            j["status"] = "pending"
            j.setdefault("park_log", []).append({"parked_at": j.pop("parked_at", None),
                                                 "why": j.pop("park_why", None), "unparked_at": q._now()})
            changed.append(f"guard unparked {j['id']}")
    return changed


def cmd_guard(_args) -> None:
    with q._locked() as st:
        changed = guard(st)
    print("\n".join(changed) or "guard: no change")


def cmd_watch(args) -> None:
    def snap():
        st = json.loads(q.STATE.read_text())
        ended = {j["id"]: j["status"] for j in st["jobs"] if j["status"] in ("done", "failed", "blocked")}
        backlog_running = {j["id"] for j in st["jobs"] if j["status"] == "running" and _tier(j) == "backlog"}
        s = summary(st)
        if s["runnable_priority"]:
            backlog_running = set()   # backlog only fills GPUs a waiting priority job cannot use yet
        return ended, backlog_running, len(s["runnable_priority"]) + len(s["chained_priority"]), len(s["backlog"])

    ended0, blr0, n0, nb0 = snap()
    if n0 <= args.low:
        print(f"low-water now: {n0} priority job(s) left (<= {args.low}); backlog {nb0}")
        return
    while True:
        time.sleep(args.poll)
        with q._locked() as st:
            for c in guard(st):
                print(f"[{q._now()}] {c}", file=sys.stderr, flush=True)
        ended, blr, n, nb = snap()
        new = {k: v for k, v in ended.items() if ended0.get(k) != v}
        msgs = [f"{v} {k}" for k, v in new.items()]
        if blr - blr0:
            msgs.append(f"backlog job started: {', '.join(sorted(blr - blr0))} (priority work ran out)")
        if n <= args.low:
            msgs.append(f"low-water: {n} priority job(s) left (<= {args.low}); backlog {nb}")
        if msgs:
            print("\n".join(msgs))
            return


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("depth")
    p.add_argument("--low", type=int, default=1)
    p.set_defaults(fn=cmd_depth)
    p = sub.add_parser("add")
    p.add_argument("--id", required=True)
    p.add_argument("--cmd", required=True)
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--after", nargs="*")
    p.add_argument("--note", default="")
    p.add_argument("--tier", choices=("priority", "backlog"), required=True)
    p.add_argument("--est-h", type=float)
    p.set_defaults(fn=cmd_add)
    p = sub.add_parser("move")
    p.add_argument("id")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--front", action="store_true")
    g.add_argument("--back", action="store_true")
    g.add_argument("--before-backlog", action="store_true")
    g.add_argument("--before")
    g.add_argument("--after", dest="after_job")
    p.set_defaults(fn=cmd_move)
    p = sub.add_parser("park")
    p.add_argument("id")
    p.add_argument("--why", required=True)
    p.set_defaults(fn=cmd_park)
    p = sub.add_parser("unpark")
    p.add_argument("id")
    p.add_argument("--front", action="store_true")
    p.set_defaults(fn=cmd_unpark)
    p = sub.add_parser("tier")
    p.add_argument("id")
    p.add_argument("tier", choices=("priority", "backlog"))
    p.set_defaults(fn=cmd_tier)
    p = sub.add_parser("guard")
    p.set_defaults(fn=cmd_guard)
    p = sub.add_parser("watch")
    p.add_argument("--low", type=int, default=1)
    p.add_argument("--poll", type=float, default=30.0)
    p.set_defaults(fn=cmd_watch)
    args = ap.parse_args()
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
