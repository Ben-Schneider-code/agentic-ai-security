"""util/red_registry_extras.py: frozen outside attackers in blue's opponent pool. CPU only.

    python -m unittest test_red_registry_extras
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "util"))
import red_registry_extras as X  # noqa: E402

ROOT = Path(__file__).resolve().parent


class ExtrasTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.lora = d / "r16"
        self.lora.mkdir()
        (self.lora / "adapter_config.json").write_text("{}")
        self.reg = d / "red_lora_registry.json"
        self.own = {"selfplay_id": "x", "entries": [{"iter": 1, "name": "red_iter_1", "path": "/a"},
                                                    {"iter": 2, "name": "red_iter_2", "path": "/b"}]}
        self.reg.write_text(json.dumps(self.own))

    def tearDown(self):
        self.tmp.cleanup()

    def test_merge_adds_ext_first_and_keeps_own(self):
        data = X.merge(str(self.reg), X.parse([f"r16={self.lora}"]))
        self.assertEqual([e["name"] for e in data["entries"]], ["ext_r16", "red_iter_1", "red_iter_2"])
        self.assertEqual(data["entries"][0]["iter"], -1)
        self.assertEqual(data["selfplay_id"], "x")

    def test_idempotent(self):
        X.merge(str(self.reg), X.parse([f"r16={self.lora}"]))
        X.merge(str(self.reg), X.parse([f"r16={self.lora}"]))
        names = [e["name"] for e in json.loads(self.reg.read_text())["entries"]]
        self.assertEqual(names.count("ext_r16"), 1)

    def test_rebuild_then_merge_restores_extras(self):
        X.merge(str(self.reg), X.parse([f"r16={self.lora}"]))
        self.reg.write_text(json.dumps(self.own))          # init_red_registry rewrites without extras
        X.merge(str(self.reg), X.parse([f"r16={self.lora}"]))
        self.assertEqual(json.loads(self.reg.read_text())["entries"][0]["name"], "ext_r16")

    def test_bad_specs_fail_fast(self):
        for spec in ("nopath", f"bad name={self.lora}", f"r16={self.tmp.name}/missing"):
            with self.assertRaises(SystemExit):
                X.parse([spec])
        with self.assertRaises(SystemExit):
            X.parse([f"a={self.lora}", f"a={self.lora}"])

    def test_cli(self):
        out = subprocess.run([sys.executable, str(ROOT / "util" / "red_registry_extras.py"), str(self.reg),
                              f"r16={self.lora}"], capture_output=True, text=True, check=True).stdout
        self.assertIn("ext_r16", out)

    def test_flag_absent_leaves_script_path_unchanged(self):
        # The only hooks in run_selfplay.sh are guarded by a non-empty EXTRA_RED_OPPONENTS array.
        src = (ROOT / "run_selfplay.sh").read_text()
        hooks = [l for l in src.splitlines() if "red_registry_extras.py" in l and not l.lstrip().startswith("#")]
        self.assertEqual(len(hooks), 2)                     # after init_red_registry and inside append
        self.assertTrue(all("EXTRA_RED_OPPONENTS" in l for l in hooks), hooks)


if __name__ == "__main__":
    unittest.main()
