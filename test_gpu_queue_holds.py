"""Core-only cap and core-GPU holds (util/gpu_queue.py): old behaviour when unset."""
import importlib.util, pathlib, time

spec = importlib.util.spec_from_file_location("gq", pathlib.Path(__file__).parent / "util" / "gpu_queue.py")
gq = importlib.util.module_from_spec(spec); spec.loader.exec_module(gq)


def test_no_cap_key_keeps_old_extra_rule():
    st = {}
    assert gq.core_only(st, time.time()) is False
    assert gq.extra_policy(st, 2, time.time()) is True      # fresh window: extra allowed


def test_cap_blocks_extra_until_expiry():
    now = time.time()
    st = {"core_only_until": now + 3600}
    assert gq.extra_policy(st, 2, now) is False
    assert gq.extra_policy(st, 2, now + 7200) is True       # expired -> old rule again


def test_pick_prefers_held_then_free():
    assert gq.pick_gpus(2, [3], [5]) == ([5], [3])
    assert gq.pick_gpus(1, [3], [5]) == ([5], [])
    assert gq.pick_gpus(2, [], [5]) is None
    assert gq.pick_gpus(1, [3], []) == ([], [3])             # no holds: old path


def test_hold_only_while_work_waits():
    assert gq.plan_holds(set(), [5], 1, False, 2) == ([], [])
    assert gq.plan_holds({5}, [], 1, False, 2) == ([], [5])


def test_hold_fills_core_and_never_exceeds_it():
    assert gq.plan_holds(set(), [5], 1, True, 2) == ([5], [])
    assert gq.plan_holds(set(), [5, 7], 0, True, 2) == ([5, 7], [])
    assert gq.plan_holds(set(), [5], 2, True, 2) == ([], [])  # both core GPUs busy
    assert gq.plan_holds({5}, [], 2, True, 2) == ([], [5])    # over core: release


def test_existing_hold_kept():
    assert gq.plan_holds({5}, [7], 1, True, 2) == ([], [])
