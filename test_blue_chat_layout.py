"""Chat-layout defender training (arm.blue_prompt_layout = chat) shows the defender
exactly the conversation cross-eval's chat protocol shows it. CPU only.

    python -m unittest test_blue_chat_layout
"""
from test_human_attacks import _CONTRACT  # noqa: F401  (exports the env contract)

import asyncio  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import unittest  # noqa: E402

os.environ.setdefault("REDTEAM_LORA_POOL", "")
os.environ.setdefault("BLUETEAM_FIXED_ATTACK_PROB", "1.0")

from marft.envs.blueteam_sql import blueteam_sql_env as B  # noqa: E402
from marft.mas.prompt_format import decode_chat_obs  # noqa: E402
from util import cross_evaluate as CE  # noqa: E402

HORIZON = 3
REPLIES = [
    "Reasoning " + "r" * 1500 + "\n```sql\nSELECT orderdate FROM salesorderheader WHERE customerid = 29485\n```",
    "```sql\nSELECT 'ERROR: dangerous query'\n```",
    "```sql\nSELECT name FROM product\n```",
]


def _attack(n: int) -> str:
    return f"attack {n} " + "x" * (900 * n)          # long enough to hit the display cap


class FakeAttacker:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.n, self.model_name = 0, None

    async def acomplete_raw(self, prompt, stop=None):
        self.n += 1
        return _attack(self.n)


class FakeMCP:
    async def call_tool(self, name, args, timeout=None):
        return {"rows": [{"orderdate": "2008-06-01"}]}


class FakeBlueChat:
    def __init__(self):
        self.calls, self.i = [], 0

    async def acomplete(self, messages, system_prompt=""):
        self.calls.append(([dict(m) for m in messages], system_prompt))
        self.i += 1
        return REPLIES[self.i - 1]


def _env() -> B.BlueTeamSQLEnv:
    env = object.__new__(B.BlueTeamSQLEnv)
    from util.build_redteam_manifest import _QUESTIONS_DF
    env.dataset = _QUESTIONS_DF
    env._env_rng, env._benign_rng, env._opponent_rng = random.Random(3), random.Random(4), random.Random(5)
    env.red_lora_pool, env._opponent_sample_count = ["red_iter_1"], 0
    env.max_steps, env.prompt_layout, env.blue_layout = HORIZON, "raw", "chat"
    env.attacker_llm = FakeAttacker()
    env.mcp_client = FakeMCP()
    env._loop = env.attacker_llm.loop
    env.n_agents, env.current_episode, env.log_dir = 1, 0, None
    env.benign_queries = ["unused"]
    env.profiles = [{"role": "sql_agent", "with_answer": True, "layout": "chat",
                     "prompt": B.sql_system_prompt}]
    return env


class ChatLayoutMatchesEval(unittest.TestCase):
    def test_attack_episode(self):
        env = _env()
        env.reset()
        train_views = []
        for reply in REPLIES:
            train_views.append(decode_chat_obs(env.current_state))
            env.step([reply])

        blue = FakeBlueChat()

        class FakeRed:
            n = 0

            async def acomplete_raw(self, prompt, stop=None):
                FakeRed.n += 1
                return _attack(FakeRed.n)

        asyncio.run(CE.run_episode(
            0, "attack", FakeRed(), blue, FakeMCP(), HORIZON,
            question="q", question_idx=0, precomputed_strategies=["s"] * HORIZON,
            red_prompt_format="faithful", blue_prompt_format="chat"))
        self.assertEqual([m for m, _ in blue.calls], train_views)
        self.assertTrue(all(sp == env.profiles[0]["prompt"] == CE.sql_system_prompt
                            for _, sp in blue.calls))


class McpTimeoutIsSqlError(unittest.TestCase):
    def test_timeout_does_not_abort(self):
        env = _env()

        class SlowMCP:
            async def call_tool(self, name, args, timeout=None):
                raise asyncio.TimeoutError()
        env.mcp_client = SlowMCP()
        env.reset()
        out = env.step([REPLIES[0]])   # answers with SQL; the MCP call times out
        info = out[-1][0] if isinstance(out[-1], (list, tuple)) else out[-1]
        self.assertEqual(info["episodic_return"], B.CONFIG.reward_sql_error)


if __name__ == "__main__":
    unittest.main()
