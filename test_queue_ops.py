"""util/queue_ops.py on a scratch copy of the queue state (never the live one). CPU only.

    python -m unittest test_queue_ops
"""
import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "util"))
import gpu_queue as q  # noqa: E402
import queue_ops as Q  # noqa: E402


def _job(jid, status="pending", tier=None, after=None, gpus=1):
    j = {"id": jid, "cmd": "true", "gpus": gpus, "after": after or [], "note": "", "status": status}
    if tier:
        j["tier"] = tier
    return j


class QueueOpsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._orig = (q.QDIR, q.STATE)
        q.QDIR = Path(self.tmp.name)
        q.STATE = q.QDIR / "state.json"
        self.write([_job("done1", "done"), _job("run1", "running"), _job("p1"), _job("p2", after=["run1"]),
                    _job("b1", tier="backlog"), _job("b2", tier="backlog", gpus=2)])

    def tearDown(self):
        q.QDIR, q.STATE = self._orig
        self.tmp.cleanup()

    def write(self, jobs):
        q.STATE.write_text(json.dumps({"jobs": jobs}))

    def ids(self, status=("pending", "parked")):
        return [j["id"] for j in json.loads(q.STATE.read_text())["jobs"] if j["status"] in status]

    def run_cmd(self, fn, **kw):
        buf = io.StringIO()
        with redirect_stdout(buf):
            fn(argparse.Namespace(**kw))
        return buf.getvalue()

    def test_priority_add_goes_before_backlog(self):
        self.run_cmd(Q.cmd_add, id="new", cmd="x", gpus=1, after=None, note="", tier="priority", est_h=None)
        self.assertEqual(self.ids(), ["p1", "p2", "new", "b1", "b2"])

    def test_backlog_add_goes_to_tail(self):
        self.run_cmd(Q.cmd_add, id="nb", cmd="x", gpus=1, after=None, note="", tier="backlog", est_h=2.0)
        self.assertEqual(self.ids()[-1], "nb")

    def test_duplicate_id_refused(self):
        with self.assertRaises(SystemExit):
            self.run_cmd(Q.cmd_add, id="p1", cmd="x", gpus=1, after=None, note="", tier="priority", est_h=None)

    def test_move_front_and_before(self):
        mv = dict(front=False, back=False, before_backlog=False, before=None, after_job=None)
        self.run_cmd(Q.cmd_move, id="p2", **{**mv, "front": True})
        self.assertEqual(self.ids(), ["p2", "p1", "b1", "b2"])
        self.run_cmd(Q.cmd_move, id="b2", **{**mv, "before": "p1"})
        self.assertEqual(self.ids(), ["p2", "b2", "p1", "b1"])

    def test_running_job_does_not_move(self):
        with self.assertRaises(SystemExit):
            self.run_cmd(Q.cmd_move, id="run1", front=True, back=False, before_backlog=False, before=None, after_job=None)

    def test_park_unpark(self):
        self.run_cmd(Q.cmd_park, id="p1", why="prereq")
        st = json.loads(q.STATE.read_text())
        self.assertEqual(Q._find(st["jobs"], "p1")["status"], "parked")   # runner only starts "pending"
        self.run_cmd(Q.cmd_unpark, id="p1", front=False)
        j = Q._find(json.loads(q.STATE.read_text())["jobs"], "p1")
        self.assertEqual(j["status"], "pending")
        self.assertEqual(j["park_log"][0]["why"], "prereq")

    def test_tier_change_reorders(self):
        self.run_cmd(Q.cmd_tier, id="b1", tier="priority")
        self.assertEqual(self.ids(), ["p1", "p2", "b1", "b2"])
        self.run_cmd(Q.cmd_tier, id="p1", tier="backlog")
        self.assertEqual(self.ids(), ["p2", "b1", "b2", "p1"])

    def test_summary_counts(self):
        s = Q.summary(json.loads(q.STATE.read_text()))
        self.assertEqual([j["id"] for j in s["runnable_priority"]], ["p1"])
        self.assertEqual([j["id"] for j in s["chained_priority"]], ["p2"])
        self.assertEqual(len(s["backlog"]), 2)

    def test_watch_returns_at_low_water(self):
        out = self.run_cmd(Q.cmd_watch, low=2, poll=0.01)
        self.assertIn("low-water", out)

    def test_watch_wakes_on_backlog_start(self):
        import threading
        jobs = json.loads(q.STATE.read_text())["jobs"]
        Q._find(jobs, "p1")["status"] = "done"              # no runnable priority job left (p2 still chained)
        self.write(jobs)
        def flip():
            import time
            time.sleep(0.1)
            jobs = json.loads(q.STATE.read_text())["jobs"]
            Q._find(jobs, "b1")["status"] = "running"
            self.write(jobs)
        threading.Thread(target=flip).start()
        out = self.run_cmd(Q.cmd_watch, low=0, poll=0.05)
        self.assertIn("backlog job started: b1", out)

    def test_guard_parks_backlog_multigpu_while_priority_runnable(self):
        st = json.loads(q.STATE.read_text())
        changed = Q.guard(st)
        self.assertEqual(changed, ["guard parked b2"])          # b2 = backlog, 2 GPUs; b1 (1 GPU) untouched
        self.assertEqual(Q._find(st["jobs"], "b2")["status"], "parked")
        self.assertEqual(Q._find(st["jobs"], "b1")["status"], "pending")

    def test_guard_unparks_only_its_own_parks(self):
        jobs = [_job("done1", "done"), _job("b2", "parked", tier="backlog", gpus=2),
                _job("b3", "parked", tier="backlog", gpus=2)]
        jobs[1]["park_why"] = "tier-guard: priority work runnable"
        jobs[2]["park_why"] = "manual: fault found"
        st = {"jobs": jobs}
        changed = Q.guard(st)                                    # no priority runnable
        self.assertEqual(changed, ["guard unparked b2"])
        self.assertEqual(Q._find(st["jobs"], "b3")["status"], "parked")

    def test_guard_counts_chained_priority(self):
        jobs = [_job("run1", "running"), _job("p2", after=["run1"]), _job("b2", tier="backlog", gpus=2)]
        st = {"jobs": jobs}
        self.assertEqual(Q.guard(st), ["guard parked b2"])       # p2 waits on run1 but is still priority work

    def test_watch_quiet_on_backlog_start_while_priority_waits(self):
        import threading
        def flip():
            import time
            time.sleep(0.1)
            jobs = json.loads(q.STATE.read_text())["jobs"]
            Q._find(jobs, "b1")["status"] = "running"       # p1 is still runnable (waiting for a GPU)
            self.write(jobs)
            time.sleep(0.2)
            Q._find(jobs, "run1")["status"] = "done"
            self.write(jobs)
        threading.Thread(target=flip).start()
        out = self.run_cmd(Q.cmd_watch, low=0, poll=0.05)
        self.assertNotIn("backlog job started", out)
        self.assertIn("done run1", out)

    def test_order_guard_parks_priority_multigpu_behind_runnable_single(self):
        jobs = [_job("e1"), _job("t2", gpus=2), _job("e3")]
        st = {"jobs": jobs}
        self.assertEqual(Q.guard(st), ["guard parked t2 (order)"])   # e1 is runnable ahead of t2
        Q._find(jobs, "e1")["status"] = "running"
        self.assertEqual(Q.guard(st), ["guard unparked t2 (order)"]) # nothing runnable ahead any more
        self.assertEqual(Q._find(jobs, "t2")["status"], "pending")

    def test_order_guard_ignores_jobs_behind_and_manual_parks(self):
        jobs = [_job("t1", gpus=2), _job("e2"), _job("t3", "parked", gpus=2)]
        jobs[2]["park_why"] = "manual: hold"
        st = {"jobs": jobs}
        self.assertEqual(Q.guard(st), [])                             # e2 is behind t1; t3 manual
        self.assertEqual(Q._find(jobs, "t3")["status"], "parked")

    def test_order_unpark_keeps_backlog_parked_same_pass(self):
        jobs = [_job("e1", "running"), _job("t2", "parked", gpus=2), _job("b3", "parked", tier="backlog", gpus=2)]
        jobs[1]["park_why"] = "tier-guard: order: runnable priority work queued ahead"
        jobs[2]["park_why"] = "tier-guard: priority work runnable"
        st = {"jobs": jobs}
        changed = Q.guard(st)
        self.assertIn("guard unparked t2 (order)", changed)
        self.assertEqual(Q._find(jobs, "b3")["status"], "parked")   # t2 is now runnable priority work

    def test_depth_flags_low_and_no_backlog(self):
        self.write([_job("p1")])
        out = self.run_cmd(Q.cmd_depth, low=1)
        self.assertIn("LOW WATER", out)
        self.assertIn("NO BACKLOG", out)


if __name__ == "__main__":
    unittest.main()
