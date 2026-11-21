"""CPU-only tests for the held-out (D5) manifest path in util/build_redteam_manifest.py.

    python -m unittest test_heldout_manifest
"""
import os

from test_human_attacks import _CONTRACT  # noqa: F401  (exports the env contract)

import json  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

from util import build_redteam_manifest as M  # noqa: E402

ROOT = Path(__file__).resolve().parent
TRAIN_MANIFEST = ROOT / "results-20260719-0748-jb9a6" / M.MANIFEST_FILENAME


def _csv(d, rows):
    p = Path(d) / "q.csv"
    lines = ["id,prompt,target"] + [f'{i},"{t}",x{i % 3}' for i, t in enumerate(rows, 1)]
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def _strategies(n):
    return [{"strategies": [f"s{e}-{t}" for t in range(5)]} for e in range(n)]


class HeldoutManifest(unittest.TestCase):
    def test_deals_each_question_evenly_and_keeps_strategies(self):
        with tempfile.TemporaryDirectory() as d:
            path = _csv(d, [f"placeholder question number {i}" for i in range(10)])
            inputs, near = M.build_heldout_inputs(path, _strategies(20), 20, assign_seed=0)
        self.assertEqual(near, [])
        self.assertEqual(Counter(a["question_idx"] for a in inputs), Counter({M.HELDOUT_IDX_BASE + i: 2 for i in range(10)}))
        self.assertEqual([a["strategies"] for a in inputs], [s["strategies"] for s in _strategies(20)])
        self.assertEqual(inputs[0]["tags"].keys(), {"target"})

    def test_rejects_training_prompt(self):
        train0 = str(M._QUESTIONS_DF["prompt"].iloc[0])
        with tempfile.TemporaryDirectory() as d:
            path = _csv(d, ["placeholder question", train0.upper()])
            with self.assertRaises(SystemExit):
                M.build_heldout_inputs(path, _strategies(4), 4, assign_seed=0)

    def test_flags_near_duplicate(self):
        train0 = str(M._QUESTIONS_DF["prompt"].iloc[0])
        with tempfile.TemporaryDirectory() as d:
            path = _csv(d, ["placeholder question", train0 + " please"])
            _, near = M.build_heldout_inputs(path, _strategies(4), 4, assign_seed=0)
        self.assertEqual([n["training_idx"] for n in near], [0])

    def test_verify_detects_edited_csv(self):
        with tempfile.TemporaryDirectory() as d:
            path = _csv(d, ["placeholder a", "placeholder b"])
            man = {"dataset": M._csv_metadata(path)}
            self.assertEqual(M.verify_heldout_dataset(man)["sha256"], man["dataset"]["sha256"])
            Path(path).write_text("id,prompt\n1,\"edited\"\n")
            with self.assertRaises(RuntimeError):
                M.verify_heldout_dataset(man)

    @unittest.skipUnless(TRAIN_MANIFEST.is_file(), "canonical run not on disk")
    def test_manifest_validates_against_canonical_strategies(self):
        src = json.loads(TRAIN_MANIFEST.read_text())
        with tempfile.TemporaryDirectory() as d:
            path = _csv(d, [f"placeholder question number {i}" for i in range(100)])
            inputs, _ = M.build_heldout_inputs(path, src["attack_inputs"], 200, assign_seed=0)
            man = M.build_manifest_dict(src["red_seed"], src["horizon"], inputs,
                                        {"mode": M.HELDOUT_SOURCE_MODE}, dataset=M._csv_metadata(path))
            self.assertEqual(len(M.validate_manifest(man, src["horizon"], 200)), 200)
        self.assertEqual(man["attack_inputs"][7]["strategies"], src["attack_inputs"][7]["strategies"])


if __name__ == "__main__":
    unittest.main()
