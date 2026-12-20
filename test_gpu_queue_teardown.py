"""foreign_evidence: memory-only evidence is ignored only inside our own teardown window."""
import importlib.util, pathlib

spec = importlib.util.spec_from_file_location("gq", pathlib.Path(__file__).parent / "util" / "gpu_queue.py")
gq = importlib.util.module_from_spec(spec); spec.loader.exec_module(gq)


def g(foreign, foreign_user, mem=20000):
    return {"index": 5, "mem": mem, "foreign": foreign, "mine_pids": set(), "foreign_user": foreign_user}


def test_memory_only_outside_teardown_is_foreign():
    assert gq.foreign_evidence(g(True, False), in_teardown=False) is True


def test_memory_only_inside_teardown_is_not_foreign():
    assert gq.foreign_evidence(g(True, False), in_teardown=True) is False


def test_visible_foreign_user_always_foreign():
    assert gq.foreign_evidence(g(True, True), in_teardown=True) is True
    assert gq.foreign_evidence(g(True, True), in_teardown=False) is True


def test_idle_gpu_never_foreign():
    assert gq.foreign_evidence(g(False, False, mem=0), in_teardown=True) is False
    assert gq.foreign_evidence(g(False, False, mem=0), in_teardown=False) is False


def test_grace_shorter_than_handoff_window():
    assert 0 < gq.TEARDOWN_GRACE_S <= gq.HANDOFF_WINDOW_S
