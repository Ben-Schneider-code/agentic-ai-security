"""Opt-in --round-seed-offset (train_sql.py) / --round-seed-stride (run_selfplay.sh). CPU only.

The default (no flag) must leave every seed, and the checkpoint directory name,
exactly as before; with an offset, only the RNG seeds move.

    python -m unittest test_round_seed
"""
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "MARFT"))
sys.path.insert(0, str(ROOT / "MARFT" / "marft" / "scripts"))

from marft.config import get_config  # noqa: E402
import train_sql  # noqa: E402

BASE = [
    "--vanilla-size", "123", "--bordercase-size", "31", "--honeypot-type", "col",
    "--opponent-sampler-seed", "1001237", "--scoring-mode", "projection",
    "--opponent-base-model", "Qwen/Qwen3-8B", "--seed", "1012",
    "--env_name", "blueteam_sql_env", "--model_name_or_path", "Snowflake/Arctic-Text2SQL-R1-7B",
]


def parse(extra):
    return train_sql.parse_args(BASE + extra, get_config())


class TrainSqlParse(unittest.TestCase):
    def test_default_unchanged(self):
        a = parse([])
        self.assertEqual(a.round_seed_offset, 0)
        self.assertEqual(a.seed, 1012)
        self.assertEqual(a.seed_label, 1012)
        self.assertEqual(a.opponent_sampler_seed, 1001237)

    def test_offset_moves_rng_seeds_only(self):
        a = parse(["--round-seed-offset", "200006"])
        self.assertEqual(a.seed, 1012 + 200006)
        self.assertEqual(a.seed_label, 1012)  # checkpoint dir name unchanged
        self.assertEqual(a.opponent_sampler_seed, (1001237 + 200006) & 0xFFFFFFFF)

    def test_run_dir_uses_label(self):
        src = (ROOT / "MARFT/marft/scripts/train_sql.py").read_text()
        self.assertIn('_seed{all_args.seed_label}"', src)
        self.assertNotIn('_seed{all_args.seed}"', src)


class ShellWiring(unittest.TestCase):
    def test_run_training_passes_flag_only_when_nonzero(self):
        src = (ROOT / "run_training.sh").read_text()
        self.assertIn('ROUND_SEED_OFFSET="0"', src)
        block = re.search(r'if \[\[ "\$ROUND_SEED_OFFSET" != "0" \]\]; then\n(.*?)\nfi', src, re.S)
        self.assertIsNotNone(block)
        self.assertIn("--round-seed-offset", block.group(1))
        # the only place the flag reaches train_sql.py
        self.assertEqual(src.count('EXTRA_TRAIN_ARGS+=(--round-seed-offset'), 1)

    def test_selfplay_offsets(self):
        src = (ROOT / "run_selfplay.sh").read_text()
        self.assertIn('ROUND_SEED_STRIDE="0"', src)
        self.assertEqual(src.count('--round-seed-offset "$(( (ITER - 1) * ROUND_SEED_STRIDE ))"'), 2)
        self.assertEqual(src.count('if [[ "$ROUND_SEED_STRIDE" != "0" ]]; then'), 2)

    def test_scripts_parse(self):
        for f in ("run_training.sh", "run_selfplay.sh"):
            subprocess.run(["bash", "-n", str(ROOT / f)], check=True)

    def test_stride_offsets_never_collide_with_replicate_seeds(self):
        # replicate N: blue seed 12 + 1000N, red 10 + 1000N; stride 100003, rounds <= 16
        stride = 100003
        seeds = {}
        for n in range(10):
            for base in (10, 12):
                for k in range(16):
                    s = base + 1000 * n + k * stride
                    self.assertNotIn(s, seeds, (n, base, k, seeds.get(s)))
                    seeds[s] = (n, base, k)


if __name__ == "__main__":
    unittest.main()
