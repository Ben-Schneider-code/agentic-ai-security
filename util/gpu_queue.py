#!/usr/bin/env python3
"""Polite GPU job queue for the shared server.

HARD RULES (after 2026-11-21, when this queue took GPU 5 during a ~5-min restart gap
in another user's pipeline and broke their work):
  1. Only GPUs on the explicit allow-list (state "allowed_gpus", set with
     `allow --gpus ...` on the user's say-so) are ever used. No list -> no launches.
  2. A GPU on which ANY other user's process was seen in the last FOREIGN_COOLDOWN_S
     (10 min) is off-limits, allow-listed or not. The history is persisted in the
     state file ("foreign_seen"), so restarting the runner never forgets it.
  3. Within those, a GPU is *free* only when no process owned by another user (or invisible to us,
e.g. from a container, or unexplained memory use) has been seen on it for
FREE_AFTER_S seconds of continuous observation, and none of our own queued jobs
holds it. One job per GPU. Jobs run detached (setsid), so they outlive the runner.

State: .runtime/gpu_queue/state.json (jobs, status, gpu, pid, times, rc).
Logs:  .runtime/gpu_queue/logs/<id>.log

    python util/gpu_queue.py add --id ID --cmd 'CMD with {GPU}' [--after ID ...]
    python util/gpu_queue.py status
    python util/gpu_queue.py run [--exit-on-event]   # loop; run it detached and
                                                      # permanently (setsid nohup ...)
    python util/gpu_queue.py wait                     # block until a job finishes /
                                                      # fails / blocks; print it
Keep ``run`` up independently of whoever watches it: with --exit-on-event the queue
stalled for ~10 h while the watcher was busy (2026-11-21). Use ``wait`` to be told.
    python util/gpu_queue.py cancel --id ID           # pending only
    python util/gpu_queue.py requeue --id ID [--force]  # failed/blocked (or done) -> pending
    python util/gpu_queue.py exclude --gpu N [--reason TEXT]   # never schedule on N
    python util/gpu_queue.py include --gpu N --why TEXT        # lift an exclusion
"""
from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QDIR = ROOT / ".runtime" / "gpu_queue"
STATE = QDIR / "state.json"
LOGS = QDIR / "logs"
FREE_AFTER_S = 25
FOREIGN_COOLDOWN_S = 10 * 60   # user-set 2026-11-21; GPU-5 gap was ~5 min
POLL_S = 5
LAUNCH_GAP_S = 90    # stagger starts (ports, Postgres, vLLM load)
HANDOFF_GAP_S = 15   # min spacing for back-to-back hand-offs on a GPU we just released
HANDOFF_WINDOW_S = 300  # a GPU our job released stays ours for this long (no 25 s wait)
TEARDOWN_GRACE_S = 120   # after our job ends, memory alone on its GPU is our own teardown
IDLE_MEM_MIB = 500   # more than this with no visible process of ours = busy
# Courtesy policy (user, 2026-11-26): we keep up to CORE_GPUS busy back-to-back with
# no limit. GPUs beyond that ("extra") may be held for at most EXTRA_WINDOW_S of
# consecutive extra use; then no new extra launch until we have held <= CORE_GPUS for
# EXTRA_GAP_S. Running jobs are never killed, so a window can overrun by one job.
CORE_GPUS = 2
EXTRA_WINDOW_S = 8 * 3600
EXTRA_GAP_S = 30 * 60
# The first runnable pending multi-GPU job may hold free GPUs for itself for
# up to RESERVE_MAX_S (so single-GPU jobs behind it cannot take every GPU as it frees);
# after that the hold lapses for RESERVE_COOLDOWN_S and single-GPU jobs may backfill.
RESERVE_MAX_S = 45 * 60
RESERVE_COOLDOWN_S = 60 * 60
# Core-GPU holds (user, 2026-12-20): when one of our jobs frees a core GPU and the next
# queued job cannot start on it yet, util/gpu_hold.py keeps it (small allocation,
# honestly named) until the runner hands it to a job. Only while queued work exists and
# never beyond CORE_GPUS. A hold starts HOLD_AFTER_S after the release, so a normal
# back-to-back hand-off never creates one.
HOLD_AFTER_S = 20
HOLD_SCRIPT = ROOT / "util" / "gpu_hold.py"
ME = getpass.getuser()


def core_only(st: dict, now: float) -> bool:
    """A user-set cap (state "core_only_until", epoch s): no launch above CORE_GPUS
    until then. Absent -> the extra-GPU window rule alone (old behaviour)."""
    return now < float(st.get("core_only_until") or 0)


def pick_gpus(need: int, free: list, held: list) -> tuple[list, list] | None:
    """GPUs for a job needing `need`: our held GPUs first, then free ones.
    None if together they are not enough."""
    h = sorted(held)[:need]
    f = list(free)[:need - len(h)]
    return (h, f) if len(h) + len(f) == need else None


def plan_holds(holds: set, candidates: list, n_ours: int, work_pending: bool,
               core: int) -> tuple[list, list]:
    """(GPUs to start a hold on, GPUs whose hold to stop). Holds exist only while queued
    work is pending and never take us above `core` GPUs (running jobs + holds)."""
    if not work_pending:
        return [], sorted(holds)
    excess = n_ours + len(holds) - core
    stop = sorted(holds)[:excess] if excess > 0 else []
    keep = set(holds) - set(stop)
    room = core - n_ours - len(keep)
    start = [g for g in candidates if g not in keep][:max(0, room)]
    return start, stop


@contextmanager
def _locked():
    QDIR.mkdir(parents=True, exist_ok=True)
    with open(QDIR / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        st = json.loads(STATE.read_text()) if STATE.exists() else {"jobs": []}
        yield st
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(STATE)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def cuda_index_map() -> dict[int, int]:
    """nvidia-smi (NVML/PCI) index -> CUDA device index, matched by UUID.

    CUDA skips devices it cannot open, so the numbering diverges from nvidia-smi
    after a broken card (2026-11-26: nvidia-smi 6 is CUDA-invisible, so CUDA 6 is
    nvidia-smi 7). The queue schedules by nvidia-smi index (what occupancy is read
    from) and launches with the CUDA index of that same physical GPU, under
    CUDA_DEVICE_ORDER=PCI_BUS_ID. A GPU with no CUDA index is never scheduled."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
                       capture_output=True, text=True, check=True)
    smi = {u.strip().removeprefix("GPU-"): int(i) for i, u in
           (line.split(",") for line in q.stdout.strip().splitlines())}
    # One fresh process per CUDA index: device_count() can include a device that
    # then fails to open, and a failed init poisons the rest of that process.
    out = {}
    for ci in range(len(smi)):
        r = subprocess.run([sys.executable, "-c",
                            "import torch;print(torch.cuda.get_device_properties(0).uuid)"],
                           capture_output=True, text=True,
                           env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                                "CUDA_VISIBLE_DEVICES": str(ci)})
        u = r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else ""
        if u in smi:
            out[smi[u]] = ci
    return out


def snapshot() -> dict[int, dict]:
    """{gpu index: {'foreign': bool, 'mine_pids': set, 'mem': int}}"""
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    gpus = {}
    for line in q.stdout.strip().splitlines():
        i, uuid, mem = [x.strip() for x in line.split(",")]
        gpus[uuid] = {"index": int(i), "mem": int(mem), "foreign": False, "mine_pids": set(),
                      "foreign_user": False}
    a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                        "--format=csv,noheader"], capture_output=True, text=True, check=True)
    for line in a.stdout.strip().splitlines():
        if not line.strip():
            continue
        pid, uuid = [x.strip() for x in line.split(",")]
        g = gpus.get(uuid)
        if g is None:
            continue
        if not pid.isdigit():
            # Unattributable entry (e.g. "[N/A]": container or stale context). Like
            # nvtop, judge it by memory only — handled by the IDLE_MEM_MIB check below.
            continue
        user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
        if user == ME:
            g["mine_pids"].add(int(pid))
        elif user:
            g["foreign"] = True
            g["foreign_user"] = True    # another user's process is visible (hard evidence)
        # pid not visible to ps (other namespace): memory check below decides
    for g in gpus.values():
        if not g["mine_pids"] and g["mem"] > IDLE_MEM_MIB:
            g["foreign"] = True
    return {g["index"]: g for g in gpus.values()}


def cmd_add(args) -> None:
    if "{GPU}" not in args.cmd:
        raise SystemExit("FATAL: --cmd must contain {GPU}")
    if args.gpus > 1 and any(f"{{GPU{i}}}" not in args.cmd for i in range(2, args.gpus + 1)):
        raise SystemExit("FATAL: a --gpus N job must use {GPU}, {GPU2} ... {GPUN}")
    with _locked() as st:
        if any(j["id"] == args.id for j in st["jobs"]):
            raise SystemExit(f"FATAL: job {args.id} exists")
        known = {j["id"] for j in st["jobs"]}
        missing = [a for a in args.after if a not in known]
        if missing:
            raise SystemExit(f"FATAL: unknown --after {missing}")
        st["jobs"].append({"id": args.id, "cmd": args.cmd, "after": args.after, "gpus": args.gpus,
                           "note": args.note, "status": "pending", "added": _now()})
    print(f"queued {args.id}")


def cmd_cancel(args) -> None:
    with _locked() as st:
        for j in st["jobs"]:
            if j["id"] == args.id and j["status"] == "pending":
                j["status"] = "cancelled"
                print(f"cancelled {args.id}")
                return
    raise SystemExit(f"no pending job {args.id}")


def cmd_requeue(args) -> None:
    with _locked() as st:
        for j in st["jobs"]:
            ok = ("failed", "blocked", "cancelled") + (("done",) if args.force else ())
            if j["id"] == args.id and j["status"] in ok:
                j.setdefault("attempts", []).append({k: j.get(k) for k in ("gpu", "started", "ended", "rc")})
                j["status"] = "pending"
                for k in ("gpu", "pid", "started", "ended", "rc"):
                    j.pop(k, None)
                print(f"requeued {args.id}")
                return
    raise SystemExit(f"no failed/blocked job {args.id}")


def cmd_exclude(args) -> None:
    with _locked() as st:
        st.setdefault("excluded_gpus", {})[str(args.gpu)] = args.reason or ""
    print(f"excluded GPU {args.gpu}")


def cmd_include(args) -> None:
    with _locked() as st:
        reason = st.setdefault("excluded_gpus", {}).pop(str(args.gpu), None)
        st.setdefault("allow_log", []).append({"at": _now(), "included": args.gpu, "why": args.why,
                                               "was_excluded_for": reason})
    print(f"GPU {args.gpu} no longer excluded" + ("" if reason is not None else " (was not excluded)"))


def cmd_cap(args) -> None:
    """Set (or with --hours 0, lift) the core-only cap: no launch above CORE_GPUS."""
    with _locked() as st:
        if args.hours > 0:
            st["core_only_until"] = time.time() + args.hours * 3600
            st["core_only_why"] = args.why
        else:
            st.pop("core_only_until", None)
            st.pop("core_only_why", None)
    print(f"core-only cap {'set for %g h' % args.hours if args.hours > 0 else 'lifted'}")


def cmd_wait(_args) -> None:
    def ended():
        st = json.loads(STATE.read_text()) if STATE.exists() else {"jobs": []}
        return {j["id"]: j["status"] for j in st["jobs"] if j["status"] in ("done", "failed", "blocked")}
    seen = ended()
    while True:
        time.sleep(10)
        now = ended()
        new = {k: v for k, v in now.items() if seen.get(k) != v}
        if new:
            for k, v in new.items():
                print(f"{v} {k}")
            return


def cmd_allow(args) -> None:
    with _locked() as st:
        st["allowed_gpus"] = sorted(set(args.gpus))
        st.setdefault("allow_log", []).append({"at": _now(), "gpus": st["allowed_gpus"], "why": args.why})
    print(f"allowed GPUs: {sorted(set(args.gpus))}")


def cmd_status(_args) -> None:
    st = json.loads(STATE.read_text()) if STATE.exists() else {"jobs": []}
    print(f"allowed GPUs: {st.get('allowed_gpus', 'NONE (runner will not launch)')}")
    if st.get("excluded_gpus"):
        print(f"excluded GPUs: {st['excluded_gpus']}")
    now = time.time()
    seen = {g: round((now - t) / 3600, 1) for g, t in st.get("foreign_seen", {}).items()
            if now - t < FOREIGN_COOLDOWN_S}
    if seen:
        print(f"other users seen within the cooldown (GPU: hours ago): {seen}")
    if core_only(st, now):
        print(f"core-only cap: at most {CORE_GPUS} GPUs until "
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(float(st['core_only_until'])))}"
              f" ({st.get('core_only_why', '')})")
    for g, r in sorted(st.get("holds", {}).items()):
        print(f"hold: GPU {g} kept for {r['for']} since {r['since']} (pid {r['pid']})")
    ex = st.get("extra_policy") or {}
    if ex.get("since"):
        used = (now - ex["since"]) / 3600
        print(f"extra-GPU window: {used:.1f} h of {EXTRA_WINDOW_S/3600:.0f} h used"
              + ("" if used < EXTRA_WINDOW_S / 3600 else f" — closed; reopens {EXTRA_GAP_S//60} min after we drop to {CORE_GPUS} GPUs"))
    for j in st["jobs"]:
        extra = f"gpu {j.get('gpu')} pid {j.get('pid')} start {j.get('started','')} end {j.get('ended','')} rc {j.get('rc','')}"
        print(f"{j['status']:10s} {j['id']:28s} {extra}")


def extra_policy(st: dict, n_ours: int, now: float) -> bool:
    """Update the persisted extra-GPU window and return whether a launch may take us
    above CORE_GPUS. A consecutive extra period ends after EXTRA_GAP_S at <= CORE_GPUS."""
    ex = st.setdefault("extra_policy", {"since": None, "last_above": None})
    if ex["last_above"] is not None and n_ours <= CORE_GPUS and now - ex["last_above"] >= EXTRA_GAP_S:
        ex["since"] = ex["last_above"] = None          # gap served: fresh window
    if n_ours > CORE_GPUS:
        if ex["since"] is None:
            ex["since"] = now
        ex["last_above"] = now
    if core_only(st, now):
        return False
    return ex["since"] is None or now - ex["since"] < EXTRA_WINDOW_S


def foreign_evidence(g: dict, in_teardown: bool) -> bool:
    """Whether this snapshot entry counts as another user's use of the GPU. On a GPU in
    our own teardown window only a visible foreign process counts; elsewhere the
    memory-only rule applies as before."""
    return g["foreign_user"] if in_teardown else g["foreign"]


def _start_hold(st: dict, gpu: int, cuda: int, for_job: str) -> None:
    log = LOGS / f"hold_gpu{gpu}.log"
    p = subprocess.Popen(["setsid", sys.executable, str(HOLD_SCRIPT), "--cuda", str(cuda),
                          "--for-job", for_job, "--runner-pid", str(os.getpid())],
                         stdout=open(log, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT)
    st.setdefault("holds", {})[str(gpu)] = {"pid": p.pid, "for": for_job, "since": _now()}
    print(f"[{_now()}] hold GPU {gpu} for {for_job} (pid {p.pid})", flush=True)


def _stop_hold(st: dict, gpu: int, why: str) -> None:
    rec = st.get("holds", {}).pop(str(gpu), None)
    if rec is None:
        return
    try:
        os.killpg(rec["pid"], signal.SIGTERM)
    except OSError:
        pass
    print(f"[{_now()}] release hold on GPU {gpu} ({why})", flush=True)


def run(args) -> int:
    last_foreign: dict[int, float] = {}
    procs: dict[str, subprocess.Popen] = {}   # jobs this runner started (others: by pid)
    t0 = time.time()
    last_launch = 0.0
    released: dict[int, float] = {}   # GPU -> when OUR job on it ended (back-to-back hand-off)
    cuda_of = cuda_index_map()
    print(f"[{_now()}] nvidia-smi -> CUDA index map: {cuda_of}", flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"[{_now()}] runner up (pid {os.getpid()}), free = no foreign process for {FREE_AFTER_S}s", flush=True)
    while True:
        snap = snapshot()
        now = time.time()
        event = False
        with _locked() as st:
            jobs = st["jobs"]
            # A GPU our job holds, or released moments ago, still shows that job's memory
            # while its child processes exit (the main pid is gone, so the memory is
            # unattributed). Only a visible foreign user marks such a GPU foreign;
            # memory alone there is our own teardown, not another user.
            ours_now = {int(g) for j in jobs if j["status"] == "running"
                        for g in ([j.get("gpu")] + j.get("extra_gpus", [])) if g is not None}
            teardown = ours_now | {i for i, t in released.items() if now - t < TEARDOWN_GRACE_S}
            fs = st.setdefault("foreign_seen", {})
            for i, g in snap.items():
                if foreign_evidence(g, i in teardown):
                    last_foreign[i] = now
                    fs[str(i)] = now
            allowed = set(st.get("allowed_gpus", []))
            recently_foreign = {int(k) for k, t in fs.items() if now - t < FOREIGN_COOLDOWN_S}
            # reap
            for j in jobs:
                if j["status"] != "running":
                    continue
                p = procs.get(j["id"])
                if (p.poll() is None) if p else _alive(j["pid"]):
                    continue
                rcf = LOGS / f"{j['id']}.rc"
                j["rc"] = int(rcf.read_text().strip()) if rcf.exists() else None
                j["status"] = "done" if j["rc"] == 0 else "failed"
                j["ended"] = _now()
                for g in [j.get("gpu")] + j.get("extra_gpus", []):
                    if g is not None:
                        released[int(g)] = now
                event = True
                print(f"[{_now()}] {j['status']} {j['id']} rc={j['rc']}", flush=True)
            ours = {g for j in jobs if j["status"] == "running"
                    for g in ([j["gpu"]] + j.get("extra_gpus", []))}
            hs = st.setdefault("holds", {})
            for k in [k for k, r in hs.items() if not _alive(r["pid"])]:
                print(f"[{_now()}] hold on GPU {k} gone (pid {hs[k]['pid']})", flush=True)
                hs.pop(k)
                released[int(k)] = now   # still ours: re-held below if work still waits
            H = sorted(int(k) for k in hs)
            held = ours | set(H) | {int(g) for g in st.get("excluded_gpus", {})}
            n_ours = len(ours)
            extra_ok = extra_policy(st, n_ours, now)
            for i in [i for i, t in released.items() if now - t > HANDOFF_WINDOW_S or i in recently_foreign]:
                released.pop(i)
            ok = [i for i, g in sorted(snap.items())
                  if i in allowed and i in cuda_of and i not in recently_foreign
                  and i not in held and not g["mine_pids"]
                  and g["mem"] <= IDLE_MEM_MIB]   # teardown memory still draining: wait, don't cool down
            # A GPU our own job just released is handed straight to the next job (no
            # observation wait), so the queue keeps it back-to-back; others wait FREE_AFTER_S.
            handoff = [i for i in ok if i in released]
            fresh = [i for i in ok if i not in released
                     and now - last_foreign.get(i, t0) >= FREE_AFTER_S and now - t0 >= FREE_AFTER_S]
            gap = now - last_launch
            free = (handoff if gap >= HANDOFF_GAP_S else []) + (fresh if gap >= LAUNCH_GAP_S else [])
            status = {j["id"]: j["status"] for j in jobs}
            # Hold for the first runnable multi-GPU job (training runs are the core work).
            rs = st.setdefault("reserve", {"job": None, "since": None, "lapsed_at": None})
            head = next((j for j in jobs if j["status"] == "pending" and j.get("gpus", 1) >= 2
                         and all(status.get(a) == "done" for a in j["after"])), None)
            if head is None or head.get("gpus", 1) < 2 or head["id"] != rs["job"]:
                rs.update(job=None, since=None)
            if (head is not None and head.get("gpus", 1) >= 2 and len(free) + len(H) < head["gpus"]
                    and (rs["lapsed_at"] is None or now - rs["lapsed_at"] >= RESERVE_COOLDOWN_S)):
                if rs["job"] != head["id"]:
                    rs.update(job=head["id"], since=now)
                    print(f"[{_now()}] holding free GPUs for {head['id']} (needs {head['gpus']})", flush=True)
                if now - rs["since"] < RESERVE_MAX_S:
                    free = []          # keep them for the head job
                    usable_h = []
                else:
                    rs.update(job=None, since=None, lapsed_at=now)
                    print(f"[{_now()}] hold for {head['id']} lapsed; single-GPU jobs may backfill", flush=True)
                    usable_h = H
            else:
                usable_h = H
            launched = False
            for j in jobs:
                if launched or (not free and not usable_h):
                    break
                if j["status"] != "pending":
                    continue
                need = j.get("gpus", 1)
                pick = pick_gpus(need, free, usable_h)
                if pick is None:
                    continue   # wait for enough free GPUs; later 1-GPU jobs may still run
                hg, fg = pick
                if n_ours + len(H) - len(hg) + need > CORE_GPUS and not extra_ok:
                    continue   # extra-GPU window spent: only core (<= CORE_GPUS) launches
                if any(status.get(a) in ("failed", "cancelled") for a in j["after"]):
                    j["status"] = "blocked"
                    event = True
                    continue
                if any(status.get(a) != "done" for a in j["after"]):
                    continue
                if hg:
                    # Hand our held GPU(s) to this job: stop the hold now; the GPU comes
                    # back as a hand-off on the next poll and the job launches then.
                    for g in hg:
                        _stop_hold(st, g, f"for {j['id']}")
                        released[g] = now
                    launched = True
                    break
                gpu, extra = fg[0], fg[1:need]
                free = [g for g in free if g not in fg]
                log = LOGS / f"{j['id']}.log"
                rcf = LOGS / f"{j['id']}.rc"
                rcf.unlink(missing_ok=True)
                cmd = j["cmd"].replace("{GPU}", str(cuda_of[gpu]))
                for i, g in enumerate(extra, start=2):
                    cmd = cmd.replace(f"{{GPU{i}}}", str(cuda_of[g]))
                wrapped = f"cd {ROOT} && export CUDA_DEVICE_ORDER=PCI_BUS_ID && ( {cmd} ); echo $? > {rcf}"
                p = subprocess.Popen(["setsid", "bash", "-lc", wrapped], stdout=open(log, "a"),
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                procs[j["id"]] = p
                last_launch = now
                for g in [gpu] + list(extra):
                    released.pop(g, None)
                n_ours += need
                extra_ok = extra_policy(st, n_ours, now)
                free = []          # one launch per gap
                j.update(status="running", gpu=gpu, extra_gpus=extra, pid=p.pid, started=_now(), log=str(log),
                         cuda_index=[cuda_of[g] for g in [gpu, *extra]])
                print(f"[{_now()}] start {j['id']} on GPU {gpu} (CUDA {cuda_of[gpu]}) (pid {p.pid})", flush=True)
                launched = True
            # Core-GPU holds: keep a GPU our job just freed while queued work waits for it.
            waiting = [j for j in jobs if j["status"] == "pending"]
            H_now = {int(k) for k in st.get("holds", {})}
            cands = [] if launched else [i for i in ok if i in released and now - released[i] >= HOLD_AFTER_S
                                         and i not in H_now]
            start, stop = plan_holds(H_now, cands, n_ours, bool(waiting), CORE_GPUS)
            for g in stop:
                _stop_hold(st, g, "no queued work" if not waiting else f"over {CORE_GPUS} GPUs")
                released[g] = now
            for g in start:
                _start_hold(st, g, cuda_of[g], (head or waiting[0])["id"])
                released.pop(g, None)
            pending = [j for j in jobs if j["status"] in ("pending", "running")]
        if args.exit_on_event and event:
            return 0
        if not pending and args.exit_when_drained:
            print(f"[{_now()}] queue drained", flush=True)
            return 0
        time.sleep(POLL_S)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    a = sub.add_parser("add")
    a.add_argument("--id", required=True)
    a.add_argument("--cmd", required=True)
    a.add_argument("--after", nargs="*", default=[])
    a.add_argument("--note", default="")
    a.add_argument("--gpus", type=int, default=1, help="GPUs the job needs ({GPU}, {GPU2}, ...)")
    c = sub.add_parser("cancel")
    c.add_argument("--id", required=True)
    rq = sub.add_parser("requeue")
    rq.add_argument("--id", required=True)
    rq.add_argument("--force", action="store_true",
                    help="also requeue a 'done' job whose output failed verification")
    ex = sub.add_parser("exclude")
    ex.add_argument("--gpu", type=int, required=True)
    ex.add_argument("--reason", default="")
    inc = sub.add_parser("include", help="lift an exclusion (only on the user's say-so)")
    inc.add_argument("--gpu", type=int, required=True)
    inc.add_argument("--why", required=True)
    cp = sub.add_parser("cap", help="at most CORE_GPUS GPUs for --hours (0 lifts; only on the user's say-so)")
    cp.add_argument("--hours", type=float, required=True)
    cp.add_argument("--why", required=True)
    sub.add_parser("status")
    sub.add_parser("wait")
    al = sub.add_parser("allow", help="set the GPU allow-list (only on the user's say-so)")
    al.add_argument("--gpus", type=int, nargs="+", required=True)
    al.add_argument("--why", required=True)
    r = sub.add_parser("run")
    r.add_argument("--exit-on-event", action="store_true")
    r.add_argument("--exit-when-drained", action="store_true",
                   help="default: stay up and idle so jobs added later still run")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    return {"add": cmd_add, "cancel": cmd_cancel, "status": cmd_status, "run": run, "wait": cmd_wait, "allow": cmd_allow,
            "requeue": cmd_requeue, "exclude": cmd_exclude, "include": cmd_include, "cap": cmd_cap}[args.cmd_name](args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
