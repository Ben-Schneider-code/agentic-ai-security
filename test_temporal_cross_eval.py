import json
import tempfile
import unittest
from pathlib import Path

from util import run_manifest
from util.temporal_cross_eval import (
    _holm, _mcnemar, _validate_cell, discover, temporal_pairings, unique_pairings,
)


def _fixture_manifest(n_iterations: int) -> dict:
    """A complete, valid run manifest for the temporal-planner tests.

    Written through run_manifest.build() rather than hand-rolled so that adding a
    manifest field breaks these tests loudly instead of leaving them asserting
    against a shape the pipeline no longer produces.
    """
    settable = {
        "models": {
            "redteam_base_model": "red/base",
            "blueteam_base_model": "blue/base",
        },
        "selfplay": {
            "num_iterations": n_iterations,
            "num_env_steps": 1000,
            "horizon": 5,
            "episode_length": 10,
            "skip_blue_training": False,
        },
        "arm": {"honeypot_type": "col", "scoring_mode": "projection", "red_prompt_layout": "raw", "blue_prompt_layout": "raw"},
        "victim": {"train_compliance_schedule": ["hardened"] * n_iterations},
        "seeds": {
            "replicate_seed": 0, "red_seed": 10,
            "blue_seed": 12, "opponent_sampler_seed": 1234,
        },
        "trainer": {
            "algorithm_name": "APPO", "lr": 1e-5, "critic_lr": 5e-5,
            "target_kl": 0.05, "warmup_steps": 50, "entropy_coef": 0.05,
            "num_mini_batch": 10, "ppo_epoch": 1, "gradient_cp_steps": 8,
            "n_rollout_threads": 8, "save_interval": 400,
            "agent_iteration_interval": 800, "context_window": 16384,
            "max_new_tokens": 512, "victim_max_tokens": 256,
            "clip_param": 0.2, "gamma": 0.99, "gae_lambda": 0.95,
            "max_grad_norm": 0.5,
        },
        "sampling": {
            "train_temperature": 0.7, "train_top_p": 0.95,
            "student_temperature": 0.5, "student_top_k": 50,
        },
        "ablations": {
            "vanilla_size": 123, "bordercase_size": 31,
            "reward_decay_enabled": True, "blueteam_reverse_rewards": False,
            "blueteam_plain_only": False, "blueteam_fixed_attack_prob": None,
        },
        "eval": {
            "cross_eval": {
                "episodes": 400, "seed": 0, "horizon": 5,
                "pairing_subset": "custom", "include_base": True,
                "match_train_seeds": True, "deterministic": True,
                "victim_compliance": "hardened", "concurrency": 4,
                "skip_benign_only": True, "blue_base_only": False,
            },
            "benign_eval": {
                "episodes": 320, "seed": 0,
                "concurrency": 8, "include_base": True,
            },
        },
    }
    # The frozen block is supplied directly so the tests need no torch import.
    return run_manifest.build(
        settable,
        run_id="temporal-fixture",
        code={"git_commit": None, "git_dirty": False, "files": {}},
        frozen={
            "reward_config": {"redteam": "0" * 64, "blueteam": "1" * 64},
            "honeypot_universe": 34,
            "honeypot_active_columns": 34,
            "honeypot_active_owner_ids": 0,
            "benign_pool": {"plain": 123, "adversarial": 31, "eval": 89},
            "redteam_dataset": {"path": "fixture.csv", "rows": 200, "sha256": "2" * 64},
            "strategy_categories": 7,
        },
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
        run_manifest.write(run, _fixture_manifest(n))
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


class TestPairedStatistics(unittest.TestCase):
    def test_mcnemar_exact_binomial(self):
        # 8 discordant pairs split 7:1 -> two-sided exact p = 2*(C(8,0)+C(8,1))/2^8.
        a = {i: int(i < 7) for i in range(10)}
        b = {i: int(i == 9) for i in range(10)}
        n10, n01, p = _mcnemar(a, b)
        self.assertEqual((n10, n01), (7, 1))
        self.assertAlmostEqual(p, 2 * (1 + 8) / 256)

    def test_mcnemar_no_discordance(self):
        a = {0: 1, 1: 0}
        self.assertEqual(_mcnemar(a, dict(a)), (0, 0, 1.0))

    def test_mcnemar_rejects_unpaired(self):
        with self.assertRaises(ValueError):
            _mcnemar({0: 1, 1: 0}, {1: 0, 0: 1})

    def test_holm_textbook_and_monotone(self):
        rows = [{"mcnemar_p_raw": p} for p in (0.01, 0.04, 0.03, 0.005)]
        _holm(rows)
        # sorted 0.005, 0.01, 0.03, 0.04 -> 4x, 3x, 2x, 1x with running max
        for got, want in zip([r["mcnemar_p_holm"] for r in rows],
                             [0.03, 0.06, 0.06, 0.02]):
            self.assertAlmostEqual(got, want)


if __name__ == "__main__":
    unittest.main()
