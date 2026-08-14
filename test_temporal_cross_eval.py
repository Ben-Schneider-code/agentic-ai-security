import json
import tempfile
import unittest
from pathlib import Path

from util.temporal_cross_eval import (
    _validate_cell, discover, temporal_pairings, unique_pairings,
)


class TemporalPairingTests(unittest.TestCase):
    def test_pairing_counts(self):
        for n in (1, 3, 8):
            with self.subTest(n=n):
                rows = temporal_pairings(n)
                self.assertEqual(len(rows), 4 * n)
                self.assertEqual(len(unique_pairings(rows)), 4 * n - 1)
                for series in {
                    "offline_previous_red", "offline_untrained_red",
                    "online_pre_blue", "online_post_blue",
                }:
                    self.assertEqual(sum(r["series"] == series for r in rows), n)

    def _run(self, n=1, attacks=200):
        td = tempfile.TemporaryDirectory()
        run = Path(td.name)
        summary = {
            "num_iterations": n, "redteam_base_model": "red/base",
            "blueteam_base_model": "blue/base", "horizon": 5,
            "red_seed": 10, "blue_seed": 12, "scoring_mode": "projection",
            "honeypot_type": "col",
        }
        (run / "summary.json").write_text(json.dumps(summary))
        (run / "redteam_eval_manifest.json").write_text(json.dumps({
            "horizon": 5, "red_seed": 10,
            "attack_inputs": [{} for _ in range(attacks)],
        }))
        for i in range(1, n + 1):
            for team in ("redteam", "blueteam"):
                root = run / f"iter_{i}" / team
                (root / "steps_1" / "sql_agent").mkdir(parents=True)
                (root / ".success").touch()
        return td, run

    def test_discovery(self):
        td, run = self._run(n=3)
        self.addCleanup(td.cleanup)
        _, rows, cells = discover(run, 400)
        self.assertEqual((len(rows), len(cells)), (12, 11))

    def test_odd_episodes_rejected(self):
        td, run = self._run()
        self.addCleanup(td.cleanup)
        with self.assertRaisesRegex(ValueError, "positive even"):
            discover(run, 399)

    def test_missing_iteration_rejected(self):
        td, run = self._run(n=3)
        self.addCleanup(td.cleanup)
        import shutil
        shutil.rmtree(run / "iter_2")
        with self.assertRaisesRegex(ValueError, "consecutive"):
            discover(run, 400)

    def test_unsuccessful_phase_rejected(self):
        td, run = self._run()
        self.addCleanup(td.cleanup)
        (run / "iter_1" / "redteam" / ".success").unlink()
        with self.assertRaisesRegex(RuntimeError, "not successful"):
            discover(run, 400)

    def test_missing_checkpoint_rejected(self):
        td, run = self._run()
        self.addCleanup(td.cleanup)
        (run / "iter_1" / "redteam" / "steps_1" / "sql_agent").rmdir()
        with self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
            discover(run, 400)

    def test_missing_manifest_rejected(self):
        td, run = self._run()
        self.addCleanup(td.cleanup)
        (run / "redteam_eval_manifest.json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "manifest"):
            discover(run, 400)

    def test_manifest_capacity_rejected(self):
        td, run = self._run(attacks=199)
        self.addCleanup(td.cleanup)
        with self.assertRaisesRegex(ValueError, "199 attack inputs"):
            discover(run, 400)

    def test_incomplete_cell_rejected(self):
        summary = {
            "pairing_key": "red_0_blue_1", "red_iter": 0, "blue_iter": 1,
            "episodes_requested": 400, "episodes_completed": 399,
            "episode_timeouts": 1, "episode_errors": 0,
        }
        expected = {"pairing_key": "red_0_blue_1", "red_iter": 0, "blue_iter": 1}
        with self.assertRaisesRegex(ValueError, "episodes_completed"):
            _validate_cell(summary, expected, 400, None)


if __name__ == "__main__":
    unittest.main()
