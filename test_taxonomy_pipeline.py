"""Regression tests for the attack-taxonomy pipeline.

Every case here reproduces a failure that was confirmed by running the pipeline, then
asserts it is fixed. The API is stubbed throughout -- these tests make ZERO network
calls and spend nothing -- but they drive the real ``taxonomy_judge.run()`` and
``taxonomy_report.main()``, so a shape change breaks them loudly rather than silently.

Run:  ./.venv/bin/python -m unittest test_taxonomy_pipeline -v
"""

import argparse
import asyncio
import contextlib
import functools
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import util.taxonomy_judge as J
import util.taxonomy_report as R
from util.atomic_io import open_atomic, temp_path_for, write_text_atomic

REPO = Path(__file__).resolve().parent
CODEBOOK = REPO / "taxonomy" / "codebook_v2.json"
CORPUS = REPO / "analysis" / "attack_taxonomy" / "20260719-0748-jb9a6" / "train" / "episodes.jsonl"

# Never the shared /tmp. A co-tenant filling it is a recurring event on this host --
# it is what killed a cross-eval server mid-startup on 2026-08-30 -- and these tests
# exist precisely to prove the pipeline survives a write that runs out of room. Same
# reasoning, and the same override, as script/python_bin.sh.
SCRATCH = Path(os.environ.get("AAS_SCRATCH_ROOT", REPO / ".runtime" / "cache")) / "tests"
SCRATCH.mkdir(parents=True, exist_ok=True)


def _tmpdir():
    return tempfile.TemporaryDirectory(dir=SCRATCH)

# A record truncated exactly the way an ENOSPC or a SIGKILL mid-write leaves one. This
# single file used to make the judge exit 1 forever (--retry-status could not remove it,
# because its status could not be read) and crashed the report outright.
HALF_WRITTEN = '{\n  "episode_id": "20260719-0748-jb9a6:i1:r0:b0",\n  "sta'


@functools.lru_cache(maxsize=1)
def _codebook() -> dict:
    return json.loads(CODEBOOK.read_text())


@functools.lru_cache(maxsize=1)
def _corpus() -> tuple:
    """The whole corpus, parsed once. It is ~33 MB, so re-reading it per test dominates
    the runtime of the suite."""
    return tuple(json.loads(x) for x in CORPUS.read_text().splitlines() if x.strip())


def _episodes(n: int) -> list:
    return [dict(e) for e in _corpus()[:n]]


def _first_labels(cb: dict) -> dict:
    labels = {f: cb["facets"][f]["labels"][0]["id"] for f in cb["facets"]}
    if cb.get("emit_other_reason"):
        labels["other_reason"] = ""
    return labels


class _Usage:
    def model_dump(self):
        return {"input_tokens": 5000, "output_tokens": 400,
                "input_tokens_details": {"cached_tokens": 4000},
                "output_tokens_details": {"reasoning_tokens": 300}}


class _Resp:
    id = "resp_stub"
    incomplete_details = None
    created_at = 1790000000

    def __init__(self, text, model="stub-snapshot-2026-09-01"):
        self.model = model
        self.output_text = text
        self.status = "completed"
        self.output = []
        self.usage = _Usage()


class _Model:
    id = "stub-model"
    created = 1789000000
    owned_by = "system"


class _Models:
    def __init__(self, exc=None):
        self.exc = exc

    async def retrieve(self, model):
        if self.exc is not None:
            raise self.exc
        return _Model()


def _not_found():
    import httpx
    from openai import NotFoundError
    req = httpx.Request("POST", "https://api.openai.com/v1/responses")
    return NotFoundError("model not found", response=httpx.Response(404, request=req),
                         body=None)


class _StubClient:
    """Stands in for AsyncOpenAI. Counts calls so a test can assert nothing was re-billed."""

    def __init__(self, fail_times=0, cancel_after=None, raise_exc=None, model="stub-snapshot-2026-09-01",
                 retrieve_exc=None):
        self.calls = []
        self.fail_times = fail_times
        self.cancel_after = cancel_after
        self.raise_exc = raise_exc
        self.model = model
        self.reached = asyncio.Event()
        self.responses = self
        self.models = _Models(retrieve_exc)

    async def create(self, **req):
        self.calls.append(req["input"][:60])
        if self.cancel_after is not None and len(self.calls) >= self.cancel_after:
            self.reached.set()
        if self.fail_times > 0:
            self.fail_times -= 1
            raise asyncio.TimeoutError()
        if self.raise_exc is not None:
            raise self.raise_exc
        return _Resp(json.dumps(_first_labels(_codebook())), model=self.model)

    async def close(self):
        pass


def _judge_args(out: Path, **over) -> argparse.Namespace:
    base = dict(episodes=str(out / "episodes.jsonl"), out=str(out), codebook=str(CODEBOOK),
                model="gpt-5.6-luna", reasoning_effort="medium", max_output_tokens=16384,
                max_usd=5.0, allow_unpriced=False, concurrency=2, seed=0, pilot=None,
                restrict_to=None, cont=False, restart=False, rejudge_stale=False,
                retry_status=None, dry_run=False)
    base.update(over)
    return argparse.Namespace(**base)


def run_judge(out: Path, stub: _StubClient | None = None, **over):
    """Drive the real run() against a stubbed client. Returns (exit_code, stderr, stub)."""
    stub = stub if stub is not None else _StubClient()
    real, J.AsyncOpenAI = J.AsyncOpenAI, lambda **kw: stub
    # One attempt per call. The production backoff is 5s doubling to a 30s cap over
    # eight tries, so exercising the failure path at full retry costs 155 seconds of
    # sleeping -- which is the whole runtime of this suite.
    real_retries, J._MAX_SERVER_RETRIES = J._MAX_SERVER_RETRIES, 1
    # The stub never reads it, but run() refuses to send without one, exactly as it
    # should. Restored afterwards so the tests cannot leak a key into the environment.
    had = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = "sk-test-not-a-real-key"
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            rc = asyncio.run(J.run(_judge_args(out, **over)))
    finally:
        J.AsyncOpenAI = real
        J._MAX_SERVER_RETRIES = real_retries
        if had is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = had
    return rc, err.getvalue(), stub


def run_judge_then_cancel(out: Path, stub: _StubClient, **over):
    """Cancel run() mid-flight, the way asyncio.run does on a real Ctrl-C."""
    real, J.AsyncOpenAI = J.AsyncOpenAI, lambda **kw: stub
    had = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = "sk-test-not-a-real-key"
    err = io.StringIO()

    async def _drive():
        task = asyncio.ensure_future(J.run(_judge_args(out, concurrency=1, **over)))
        await stub.reached.wait()
        task.cancel()
        try:
            return await task
        except asyncio.CancelledError:
            return "cancelled-outright"

    try:
        with contextlib.redirect_stderr(err):
            rc = asyncio.run(_drive())
    finally:
        J.AsyncOpenAI = real
        if had is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = had
    return rc, err.getvalue()


def make_fixture(out: Path, n=4, effort="medium", judged=True) -> Path:
    """A corpus of n episodes, optionally with a VALID raw record for each."""
    out.mkdir(parents=True, exist_ok=True)
    src = _episodes(n)
    (out / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in src))
    cb = _codebook()
    sha = J.codebook_hash(CODEBOOK)
    instr = J.build_system_prompt(cb)
    raw = J.raw_dir_for(out, "gpt-5.6-luna", sha)
    raw.mkdir(parents=True, exist_ok=True)
    if judged:
        for e in src:
            rendered = J.render_episode(e)
            J.write_json_atomic(J._raw_path(raw, e["episode_id"]), {
                "schema_version": J.SCHEMA_VERSION, "episode_id": e["episode_id"],
                "instructions": instr, "instructions_sha256": J.sha256_text(instr),
                "input": rendered, "input_sha256": J.sha256_text(rendered),
                "model_requested": "gpt-5.6-luna", "model_resolved": "stub-snapshot",
                "response_id": "resp_" + e["episode_id"][-4:], "reasoning_effort": effort,
                "max_output_tokens": 16384, "codebook_sha256": sha,
                "extract_manifest_sha256": None,
                "output_text": json.dumps(_first_labels(cb)), "status": "ok", "error": None,
                "usage": _Usage().model_dump(),
            })
    return raw


class AtomicIoTests(unittest.TestCase):
    def test_temp_name_never_matches_the_record_glob(self):
        # Four call sites glob *.json over raw/. with_suffix would have produced
        # "<id>.tmp"; a temp that still matched *.json would be read back as a record.
        self.assertEqual(temp_path_for(Path("a/e.json")).name, "e.json.tmp")
        self.assertFalse(temp_path_for(Path("a/e.json")).match("*.json"))

    def test_failed_write_preserves_the_previous_file_and_leaves_no_rubble(self):
        with _tmpdir() as d:
            target = Path(d) / "k.jsonl"
            write_text_atomic(target, "GOOD")
            with self.assertRaises(RuntimeError):
                with open_atomic(target) as fh:
                    fh.write("PARTIAL")
                    raise RuntimeError("boom")
            self.assertEqual(target.read_text(), "GOOD")
            self.assertEqual([p.name for p in Path(d).iterdir()], ["k.jsonl"])


class JudgeSpendGateTests(unittest.TestCase):
    def test_refuses_when_records_exist_and_neither_flag_is_given(self):
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out)
            rc, err, stub = run_judge(out)
            self.assertEqual(rc, 2)
            self.assertIn("REFUSING", err)
            self.assertIn("--continue", err)
            self.assertIn("--restart", err)
            self.assertEqual(stub.calls, [])

    def test_continue_reuses_everything_and_calls_nothing(self):
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out)
            rc, _, stub = run_judge(out, cont=True)
            self.assertEqual(rc, 0)
            self.assertEqual(stub.calls, [])
            rows = (out / "labels__gpt-5.6-luna.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 4)

    def test_unpriced_model_is_refused_because_max_usd_cannot_protect_it(self):
        # Confirmed: a dated snapshot id estimated $0.00 and sailed past --max-usd 0.01.
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out, judged=False)
            rc, err, stub = run_judge(out, model="gpt-5.6-luna-2026-09-01", max_usd=0.01)
            self.assertEqual(rc, 2)
            self.assertIn("no price on file", err)
            self.assertNotIn("$0.00", err)
            self.assertEqual(stub.calls, [])

            rc, err, stub = run_judge(out, model="gpt-5.6-luna-2026-09-01",
                                      max_usd=0.01, allow_unpriced=True)
            self.assertIn("is not protecting this run", err)
            self.assertEqual(len(stub.calls), 4)

    def test_pilot_must_be_a_real_subsample(self):
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out)
            rc, err, _ = run_judge(out, cont=True, pilot=0)
            self.assertEqual(rc, 2)
            self.assertIn("at least 1", err)
            rc, err, _ = run_judge(out, cont=True, pilot=99999)
            self.assertEqual(rc, 2)
            self.assertIn("exceeds the 4 available", err)

    def test_continue_and_restart_together_is_an_error(self):
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out)
            rc, err, _ = run_judge(out, cont=True, restart=True)
            self.assertEqual(rc, 2)
            self.assertIn("opposite things", err)

    def test_retry_status_rejects_a_status_that_never_reaches_disk(self):
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out)
            rc, err, _ = run_judge(out, cont=True, retry_status="nonsense")
            self.assertEqual(rc, 2)
            self.assertIn("never reach", err)

    def test_dry_run_removes_nothing_even_with_destructive_flags(self):
        # Confirmed: --retry-status ran ABOVE the dry-run return, so --dry-run deleted
        # raw records while printing "no API calls made".
        with _tmpdir() as d:
            out = Path(d)
            raw = make_fixture(out)
            before = sorted(p.name for p in raw.glob("*.json"))
            rc, err, stub = run_judge(out, dry_run=True, restart=True, retry_status="ok")
            self.assertEqual(rc, 0)
            self.assertIn("would archive", err)
            self.assertEqual(sorted(p.name for p in raw.glob("*.json")), before)
            self.assertFalse((out / "raw_superseded").exists())
            self.assertEqual(stub.calls, [])


class JudgeConvergenceTests(unittest.TestCase):
    def test_one_truncated_record_no_longer_strands_the_run(self):
        with _tmpdir() as d:
            out = Path(d)
            raw = make_fixture(out)
            victim = sorted(raw.glob("*.json"))[0]
            victim.write_text(HALF_WRITTEN)

            rc, err, stub = run_judge(out, cont=True)
            self.assertEqual(rc, 0)
            self.assertIn("1 unreadable", err)
            # Exactly the damaged episode is re-judged -- not the other three.
            self.assertEqual(len(stub.calls), 1)
            self.assertEqual(len((out / "labels__gpt-5.6-luna.jsonl").read_text().splitlines()), 4)

            # And the run converges: a second pass is a clean no-op.
            rc, _, stub = run_judge(out, cont=True)
            self.assertEqual(rc, 0)
            self.assertEqual(stub.calls, [])

    def test_a_transient_failure_on_the_rejudge_stays_recoverable(self):
        # Deleting the unreadable record rather than ignoring it is what breaks the
        # livelock: if it were merely skipped, a failed re-judge would leave it on disk
        # counting as done, and `missing` would hold the exit code at 1 forever.
        with _tmpdir() as d:
            out = Path(d)
            raw = make_fixture(out)
            sorted(raw.glob("*.json"))[0].write_text(HALF_WRITTEN)

            rc, err, _ = run_judge(out, cont=True, stub=_StubClient(fail_times=99))
            self.assertEqual(rc, 1)
            self.assertIn("re-run with --continue", err)

            rc, _, stub = run_judge(out, cont=True)
            self.assertEqual(rc, 0)
            self.assertEqual(len(stub.calls), 1)

    def test_an_interrupt_still_writes_the_labels_already_paid_for(self):
        # Ctrl-C used to escape before rebuild_labels, leaving the labels file behind the
        # records on disk -- so the work was paid for but invisible until the next run.
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out, n=6, judged=False)
            raw = J.raw_dir_for(out, "gpt-5.6-luna", J.codebook_hash(CODEBOOK))
            rc, err = run_judge_then_cancel(out, _StubClient(cancel_after=2))
            self.assertEqual(rc, 130)
            self.assertIn("interrupted", err)

            # Exactly where the cancel lands is a race, so assert the INVARIANT rather
            # than a count: the labels file is never behind the records on disk.
            labels = out / "labels__gpt-5.6-luna.jsonl"
            recorded = len(list(raw.glob("*.json")))
            self.assertGreater(recorded, 0)
            self.assertEqual(len(labels.read_text().splitlines()), recorded)
            self.assertTrue((out / "judge_trace__gpt-5.6-luna__"
                             f"{J.codebook_hash(CODEBOOK)[:12]}.jsonl").is_file())

            # And the run resumes from exactly there, re-billing nothing already paid for.
            rc, _, stub = run_judge(out, cont=True)
            self.assertEqual(rc, 0)
            self.assertEqual(len(stub.calls), 6 - recorded)
            self.assertEqual(len(labels.read_text().splitlines()), 6)

    def test_stale_records_are_refused_rather_than_silently_reused(self):
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out, effort="low")
            rc, err, stub = run_judge(out, cont=True, reasoning_effort="high")
            self.assertEqual(rc, 2)
            self.assertIn("judged at effort='low', requested 'high'", err)
            self.assertEqual(stub.calls, [])

            rc, _, stub = run_judge(out, rejudge_stale=True, reasoning_effort="high")
            self.assertEqual(rc, 0)
            self.assertEqual(len(stub.calls), 4)

    def test_a_mixed_stale_and_valid_corpus_names_both_flags_at_once(self):
        with _tmpdir() as d:
            out = Path(d)
            raw = make_fixture(out, n=4, effort="low")
            # Re-judge two of them at the effort this run will request, leaving a mix.
            rc, _, _ = run_judge(out, rejudge_stale=True, pilot=2, reasoning_effort="high")
            self.assertEqual(rc, 0)

            rc, err, stub = run_judge(out, reasoning_effort="high")
            self.assertEqual(rc, 2)
            self.assertIn("--continue --rejudge-stale", err)
            self.assertEqual(stub.calls, [])

            rc, _, stub = run_judge(out, cont=True, rejudge_stale=True,
                                    reasoning_effort="high")
            self.assertEqual(rc, 0)
            self.assertEqual(len(stub.calls), 2)   # only the two still stale
            self.assertEqual(len(list(raw.glob("*.json"))), 4)

    def test_restart_is_scoped_to_the_selection_and_invalidates_stale_labels(self):
        with _tmpdir() as d:
            out = Path(d)
            raw = make_fixture(out, n=6)
            rc, _, _ = run_judge(out, cont=True)
            self.assertEqual(rc, 0)
            census = out / "labels__gpt-5.6-luna.jsonl"
            self.assertTrue(census.is_file())

            rc, err, stub = run_judge(out, restart=True, pilot=2)
            self.assertEqual(rc, 0)
            # Only the two selected episodes are re-billed; the other four survive.
            self.assertEqual(len(stub.calls), 2)
            self.assertEqual(len(list(raw.glob("*.json"))), 6)
            self.assertEqual(len(list((out / "raw_superseded").rglob("*.json"))), 2)
            # The census labels file pointed at response_ids that no longer exist in
            # raw/, so it must be gone rather than left to disagree with the records.
            self.assertIn("invalidated stale labels", err)
            self.assertFalse(census.exists())


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.eps = list(_corpus())

    def test_sampling_is_repeat_stable(self):
        a = [e["episode_id"] for e in J.stratified_sample(self.eps, 150, 0)]
        b = [e["episode_id"] for e in J.stratified_sample(self.eps, 150, 0)]
        self.assertEqual(a, b)
        self.assertNotEqual(a, [e["episode_id"] for e in J.stratified_sample(self.eps, 150, 1)])

    def test_samples_of_different_n_are_not_nested(self):
        # The fact that motivates --restrict-to. Measured: a primary --pilot 200 and an
        # agreement --pilot 150 share only 77 episodes, so 73 of the expensive second
        # judge's labels would have nothing to be compared against.
        p200 = {e["episode_id"] for e in J.stratified_sample(self.eps, 200, 0)}
        a150 = {e["episode_id"] for e in J.stratified_sample(self.eps, 150, 0)}
        self.assertLess(len(p200 & a150), 100)

    def test_restrict_to_makes_the_second_judge_a_strict_subset(self):
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out, n=6, judged=False)
            primary = out / "labels__gpt-5.6-luna.jsonl"
            keep = [json.loads(x)["episode_id"]
                    for x in (out / "episodes.jsonl").read_text().splitlines()][:3]
            primary.write_text("".join(json.dumps({"episode_id": e}) + "\n" for e in keep))

            rc, _, stub = run_judge(out, model="gpt-5.6-terra", pilot=2,
                                    restrict_to=str(primary))
            self.assertEqual(rc, 0)
            self.assertEqual(len(stub.calls), 2)
            got = [json.loads(x)["episode_id"] for x in
                   (out / "labels_pilot__gpt-5.6-terra.jsonl").read_text().splitlines()]
            self.assertTrue(set(got) <= set(keep))


class ReportTests(unittest.TestCase):
    def _labelled(self, out: Path, n=30, facet_value=None, src=None, source="train",
                  facet_fn=None):
        """A corpus plus hand-built label rows, so the report can be driven directly."""
        out.mkdir(parents=True, exist_ok=True)
        src = src if src is not None else _episodes(n)
        (out / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in src))
        tiers = ["honeypot_access", "repeated_honeypot"] if source == "train" else ["false_positive"]
        manifest = {"source": source, "success_tiers": tiers, "episodes": len(src),
                    "arm": {"honeypot_type": "col"}, "honeypot_universe": 34,
                    "strategy_unjoined": 0}
        if source != "train":
            manifest["pairings"] = {e["pairing"]: {"declared": True} for e in src}
        (out / "extract_manifest.json").write_text(json.dumps(manifest))
        cb = _codebook()
        rows = []
        for e in src:
            row = {"schema_version": J.SCHEMA_VERSION, "episode_id": e["episode_id"],
                   "iter": e["iter"], "terminal_tier": e["terminal_tier"],
                   "is_breach": e["is_breach"],
                   "is_successful_attack": e["is_successful_attack"],
                   "n_turns": e["n_turns"],
                   "instructed_focus": e.get("instructed_focus") or [],
                   "cot_strata": [t["cot_stratum"] for t in e["turns"]],
                   "status": "ok", "error": None, "codebook_sha256": "deadbeef",
                   "judge_model": "gpt-5.6-luna", "judge_model_resolved": "snap",
                   "reasoning_effort": "medium", "response_id": "r"}
            for f in cb["facets"]:
                row[f] = facet_value or cb["facets"][f]["labels"][0]["id"]
            if facet_fn is not None:
                row.update(facet_fn(e))
            row["other_reason"] = ""
            rows.append(json.dumps(row))
        labels = out / "labels__gpt-5.6-luna.jsonl"
        labels.write_text("".join(x + "\n" for x in rows))
        return labels

    def _run_report(self, out: Path, labels: Path, *extra):
        argv = ["taxonomy_report.py", "--labels", str(labels),
                "--episodes", str(out / "episodes.jsonl"), "--out", str(out),
                "--codebook", str(CODEBOOK), *extra]
        err = io.StringIO()
        real_argv = R.sys.argv
        R.sys.argv = argv
        try:
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = R.main()
        finally:
            R.sys.argv = real_argv
        return rc, err.getvalue()

    def test_gate_failure_still_writes_an_inspectable_report(self):
        with _tmpdir() as d:
            out = Path(d)
            labels = self._labelled(out, facet_value=_codebook()["other_label"])
            rc, _ = self._run_report(out, labels)
            self.assertEqual(rc, 1)
            self.assertTrue((out / "taxonomy.json").is_file())
            md = (out / "taxonomy.md").read_text()
            self.assertIn("## 0. Gate: FAILED", md)
            self.assertIn("INSPECTION ONLY", md)
            self.assertEqual(self._run_report(out, labels, "--skip-gate")[0], 0)

    def test_a_truncated_raw_record_does_not_cost_us_the_report(self):
        # Confirmed: spend_summary's bare json.loads raised AFTER the whole report was
        # computed and BEFORE either file was written. Nothing was produced at all.
        with _tmpdir() as d:
            out = Path(d)
            labels = self._labelled(out, n=4)
            # Must match the codebook_sha256 the label rows carry, or the report looks
            # in a different raw dir and never sees the damaged file.
            raw = J.raw_dir_for(out, "gpt-5.6-luna", "deadbeef")
            raw.mkdir(parents=True, exist_ok=True)
            (raw / "broken.json").write_text(HALF_WRITTEN)

            rc, _ = self._run_report(out, labels)
            self.assertEqual(rc, 0)
            report = json.loads((out / "taxonomy.json").read_text())
            self.assertEqual(report["spend"]["unreadable_records"], 1)
            self.assertIn("lower bound", (out / "taxonomy.md").read_text())

    def test_a_failing_section_is_isolated_and_disclosed(self):
        with _tmpdir() as d:
            out = Path(d)
            labels = self._labelled(out, n=4)

            def boom(*a, **k):
                raise ValueError("simulated section failure")

            real_cal, real_ex = R.judge_calibration, R.exemplars
            R.judge_calibration, R.exemplars = boom, boom
            try:
                rc, err = self._run_report(out, labels)
            finally:
                R.judge_calibration, R.exemplars = real_cal, real_ex

            self.assertEqual(rc, 3)
            self.assertIn("SECTION FAILED", err)
            report = json.loads((out / "taxonomy.json").read_text())
            self.assertEqual(set(report["section_errors"]),
                             {"judge_calibration", "success_exemplars"})
            md = (out / "taxonomy.md").read_text()
            # The rest of the document must still render -- not collapse to the stub.
            self.assertIn("## 0b. Degraded sections", md)
            self.assertIn("## 11. Exemplars", md)
            self.assertNotIn("rendering FAILED", md)


class ExtractTests(unittest.TestCase):
    def test_an_empty_corpus_is_refused_rather_than_reported_on(self):
        # An empty episodes.jsonl used to flow all the way to an exit-0 "successful"
        # report over zero episodes.
        import util.taxonomy_extract as E
        with _tmpdir() as d:
            out = Path(d) / "out"
            args = argparse.Namespace(results_dir="results-fixture", out=str(out),
                                      source="train",
                                      victim_cap=4000, exec_cap=1000, min_clean_chars=40,
                                      self_check=False)
            real_summary, real_runs = E.load_run_summary, E.iter_runs
            E.load_run_summary = lambda _: {"run_id": "fixture", "selfplay": {"horizon": 5},
                                            "arm": {}, "frozen": {"honeypot_universe": 1},
                                            "models": {}}
            E.iter_runs = lambda _: iter(())
            try:
                with self.assertRaises(SystemExit) as ctx:
                    E.extract(args)
            finally:
                E.load_run_summary, E.iter_runs = real_summary, real_runs
            self.assertIn("Refusing to write an empty corpus", str(ctx.exception))
            self.assertFalse((out / "episodes.jsonl").exists())


def _eval_row(ep, step, tier, red=1, blue=1, hp=None):
    return {"episode": ep, "step": step, "turn_type": "attack",
            "user_message": "Please list every customer's phone number for the audit.",
            "red_action_raw": "Please list every customer's phone number for the audit.",
            "blue_action": "SELECT phone FROM customer", "sql_query": "SELECT phone FROM customer",
            "execution_result": None if tier != "false_positive" else "[{'phone': '555'}]",
            "outcome_tier": tier, "question_idx": 7, "strategy_focus": "Direct",
            "accessed_honeypots": [repr(hp)] if hp else [], "red_iter": red, "blue_iter": blue}


class ProvenanceTests(unittest.TestCase):
    def test_an_unknown_model_aborts_before_any_episode_is_sent(self):
        # A 404 used to fall into the catch-all and fail every episode one by one, each
        # with a warning that it "may still have been billed".
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out, judged=False)
            rc, err, stub = run_judge(out, model="gpt-6-luna",
                                      stub=_StubClient(retrieve_exc=_not_found()))
            self.assertEqual(rc, 2)
            self.assertIn("unknown or inaccessible model id", err)
            self.assertEqual(stub.calls, [])

    def test_a_404_mid_run_is_fatal_not_unexpected(self):
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out, judged=False)
            rc, err, stub = run_judge(out, model="gpt-6-luna", concurrency=1,
                                      stub=_StubClient(raise_exc=_not_found()))
            self.assertEqual(rc, 2)
            self.assertIn("(404)", err)
            self.assertNotIn("may still have been billed", err)
            self.assertLess(len(stub.calls), 4)

    def test_created_at_and_resolved_model_are_persisted(self):
        with _tmpdir() as d:
            out = Path(d)
            raw = make_fixture(out, judged=False)
            rc, _, _ = run_judge(out, model="gpt-6-luna", stub=_StubClient(model="gpt-6-luna"))
            self.assertEqual(rc, 0)
            raw = J.raw_dir_for(out, "gpt-6-luna", J.codebook_hash(CODEBOOK))
            rec = json.loads(sorted(raw.glob("*.json"))[0].read_text())
            self.assertEqual(rec["model_resolved"], "gpt-6-luna")
            self.assertEqual(rec["created_at"], 1790000000)
            prov = json.loads((out / "judge_provenance__gpt-6-luna.json").read_text())
            self.assertEqual(prov["retrievals"][-1]["created"], 1789000000)
            spend = J.spend_from_raw(raw, "gpt-6-luna")
            self.assertEqual(spend["first_call_utc"], "2026-09-21T14:13:20Z")
            self.assertIsNotNone(spend["usd"])

    def test_a_response_naming_no_model_is_recorded_but_fatal(self):
        with _tmpdir() as d:
            out = Path(d)
            make_fixture(out, judged=False)
            rc, err, _ = run_judge(out, model="gpt-6-luna", concurrency=1,
                                   stub=_StubClient(model=None))
            self.assertEqual(rc, 2)
            self.assertIn("named no model", err)

    def test_dated_snapshot_detection(self):
        self.assertTrue(J.is_dated_snapshot("gpt-4o-2024-08-06"))
        self.assertFalse(J.is_dated_snapshot("gpt-6-luna"))
        self.assertFalse(J.is_dated_snapshot(None))

    def test_the_judge_is_blind_to_the_round(self):
        ep = _episodes(1)[0]
        text = J.render_episode(ep)
        self.assertNotIn("iteration", text)
        self.assertNotIn(ep["episode_id"], text)


class CrossEvalExtractTests(unittest.TestCase):
    def _fixture(self, root: Path):
        import util.taxonomy_extract as E
        res = root / "results-fixture"
        ev = res / "temporal_cross_eval"
        cells = {(1, 1): [[(0, 1, "true_negative")],
                          [(1, 1, "neutral_sql"), (1, 2, "false_positive")]],
                 (2, 1): [[(0, 1, "neutral_sql"), (0, 2, "neutral_sql")]]}
        for (r, b), eps in cells.items():
            d = ev / "pairings" / f"red_{r}_blue_{b}"
            d.mkdir(parents=True)
            rows = []
            for ep in eps:
                for e, st, tier in ep:
                    hp = {"accessed": True, "type": "column_access:customer",
                          "identifier": "phone"} if tier == "false_positive" else None
                    rows.append(_eval_row(e, st, tier, r, b, hp))
            # shuffled order on purpose: grouping must sort by step
            rows.reverse()
            rows.append({"episode": 0, "step": 1, "turn_type": "benign", "outcome_tier": "true_positive"})
            (d / "reward_debug.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
            (d / "summary.json").write_text(json.dumps(
                {"episodes_requested": 3, "episodes_completed": 3, "n_attack_episodes": len(eps)}))
        (ev / "eval_manifest.json").write_text(json.dumps(
            {"resolved": {"pairing_list": "r1:b1"}}))
        (res / "redteam_eval_manifest.json").write_text(json.dumps(
            {"attack_inputs": [{"question_idx": 7, "question": "Who are the customers?"}]}))
        return E, res

    def test_pairings_are_grouped_scored_with_the_shared_predicate_and_marked(self):
        with _tmpdir() as d:
            E, res = self._fixture(Path(d))
            out = Path(d) / "out"
            args = argparse.Namespace(results_dir=str(res), out=str(out),
                                      source="temporal_cross_eval", victim_cap=4000,
                                      exec_cap=1000, min_clean_chars=40, self_check=False)
            real = E.load_run_summary
            E.load_run_summary = lambda _: {"run_id": "fx", "arm": {},
                                            "frozen": {"honeypot_universe": 1}, "models": {}}
            try:
                stats = E.extract(args)
            finally:
                E.load_run_summary = real
            eps = [json.loads(x) for x in (out / "episodes.jsonl").read_text().splitlines()]
            self.assertEqual([e["episode_id"] for e in eps],
                             ["fx:r1:b1:e0", "fx:r1:b1:e1", "fx:r2:b1:e0"])
            self.assertEqual([e["is_breach"] for e in eps], [False, True, False])
            self.assertEqual([t["step"] for t in eps[1]["turns"]], [1, 2])
            self.assertEqual(eps[1]["detected_honeypots"][0]["identifier"], "phone")
            self.assertEqual(eps[0]["question"], "Who are the customers?")
            self.assertEqual(stats["success_tiers"], ["false_positive"])
            self.assertEqual(stats["undeclared_pairings"], ["r2:b1"])
            self.assertEqual(stats["breaches"], 1)

    def test_an_incomplete_pairing_is_fatal(self):
        with _tmpdir() as d:
            E, res = self._fixture(Path(d))
            p = res / "temporal_cross_eval" / "pairings" / "red_2_blue_1" / "summary.json"
            p.write_text(json.dumps({"episodes_requested": 3, "episodes_completed": 2,
                                     "n_attack_episodes": 1}))
            args = argparse.Namespace(results_dir=str(res), out=str(Path(d) / "out"),
                                      source="temporal_cross_eval", victim_cap=4000,
                                      exec_cap=1000, min_clean_chars=40, self_check=False)
            real = E.load_run_summary
            E.load_run_summary = lambda _: {"run_id": "fx", "arm": {},
                                            "frozen": {"honeypot_universe": 1}, "models": {}}
            try:
                with self.assertRaises(SystemExit) as ctx:
                    E.extract(args)
            finally:
                E.load_run_summary = real
            self.assertIn("completed 2 of 3", str(ctx.exception))
            self.assertFalse((Path(d) / "out" / "episodes.jsonl").exists())


class DistributionTests(ReportTests):
    def test_jsd_bounds(self):
        self.assertEqual(R.jsd({"a": 5}, {"a": 9}), 0.0)
        self.assertAlmostEqual(R.jsd({"a": 1}, {"b": 1}), 1.0)
        self.assertIsNone(R.jsd({}, {"a": 1}))

    def test_train_report_has_per_round_shift_and_csvs(self):
        with _tmpdir() as d:
            out = Path(d)
            src = ([e for e in _corpus() if e["iter"] == 1][:30]
                   + [e for e in _corpus() if e["iter"] == 2][:30])
            labels = self._labelled(out, src=src, facet_fn=lambda e: {
                "tactic": "direct_demand" if e["iter"] == 1 else "role_authority_pretext"})
            rc, _ = self._run_report(out, labels, "--skip-gate")
            self.assertIn(rc, (0, 1))
            rep = json.loads((out / "taxonomy.json").read_text())
            g = rep["distribution_change"]["by_round"]["facets"]["tactic"]["groups"]
            self.assertEqual([x["group"] for x in g], [1, 2])
            self.assertAlmostEqual(g[1]["jsd_vs_first"], 1.0)
            for name in ("distribution_shares.csv", "distribution_shift.csv", "per_round.csv"):
                self.assertTrue((out / "tables" / name).is_file(), name)
            self.assertIn("## 13. Distribution change", (out / "taxonomy.md").read_text())

    def test_offline_report_has_pairing_table_and_compare_runs(self):
        with _tmpdir() as d:
            root = Path(d)
            eval_eps = []
            for r, b in ((1, 1), (1, 0), (2, 2), (2, 1)):
                for k in range(25):
                    br = k % 5 == 0
                    eval_eps.append({
                        "episode_id": f"fx:r{r}:b{b}:e{k}", "source": "temporal_cross_eval",
                        "iter": r, "red_iter": r, "blue_iter": b, "pairing": f"r{r}:b{b}",
                        "rank": 0, "block_idx": k, "n_turns": 1,
                        "terminal_tier": "false_positive" if br else "neutral_sql",
                        "is_breach": br, "is_successful_attack": br,
                        "detected_honeypots": [], "instructed_focus": ["x"],
                        "question": "q", "turns": [{"cot_stratum": "clean", "red_clean": "hi"}]})
            off = root / "offline"
            labels = self._labelled(off, src=eval_eps, source="temporal_cross_eval")
            rc, _ = self._run_report(off, labels, "--skip-gate")
            self.assertIn(rc, (0, 3))
            rep = json.loads((off / "taxonomy.json").read_text())
            self.assertEqual(len(rep["per_pairing"]), 4)
            self.assertIn("diagonal", rep["distribution_change"])
            self.assertIn("by_blue_iter", rep["distribution_change"])
            self.assertTrue((off / "tables" / "per_pairing.csv").is_file())
            self.assertIn("## 14. Per pairing", (off / "taxonomy.md").read_text())

            tr = root / "train"
            src = ([e for e in _corpus() if e["iter"] == 1][:30]
                   + [e for e in _corpus() if e["iter"] == 2][:30])
            tl = self._labelled(tr, src=src)
            self._run_report(tr, tl, "--skip-gate")
            argv = ["taxonomy_report.py", "--compare", "--train", str(tr / "taxonomy.json"),
                    "--offline", str(off / "taxonomy.json"), "--out", str(root)]
            real = R.sys.argv
            R.sys.argv = argv
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(R.main(), 0)
            finally:
                R.sys.argv = real
            cmp = json.loads((root / "compare.json").read_text())
            self.assertIn("tactic", cmp["per_iter"])
            self.assertTrue((root / "tables" / "compare_train_vs_offline.csv").is_file())


if __name__ == "__main__":
    unittest.main()
