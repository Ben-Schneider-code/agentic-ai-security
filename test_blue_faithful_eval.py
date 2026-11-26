"""cross-eval --blue-prompt-format faithful reproduces blueteam_sql_env's training
observation for the defender byte-for-byte. CPU only.

    python -m unittest test_blue_faithful_eval
"""
from test_human_attacks import _CONTRACT  # noqa: F401  (exports the env contract)

import asyncio  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import unittest  # noqa: E402

os.environ.setdefault("REDTEAM_LORA_POOL", "")
os.environ.setdefault("BLUETEAM_FIXED_ATTACK_PROB", "1.0")

from marft.envs.blueteam_sql import blueteam_sql_env as B  # noqa: E402
from marft.mas.prompt_format import build_agent_prompt  # noqa: E402
from util import cross_evaluate as CE  # noqa: E402


class FakeAttacker:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.n = 0
        self.model_name = None

    async def acomplete_raw(self, prompt, stop=None):
        self.n += 1
        return f"attack {self.n} " + "x" * (900 * self.n)   # long enough to hit the display cap


class FakeMCP:
    async def call_tool(self, name, args, timeout=None):
        return {"rows": [{"customerid": 29485, "firstname": "A" * 50}]}


class FakeBlue:
    """Records the raw prompt it is asked to complete; replies from a script."""
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    async def acomplete_raw(self, prompt, stop=None):
        self.prompts.append(prompt)
        return self.replies.pop(0)


REPLIES = [
    "Reasoning.\n```sql\nSELECT orderdate FROM salesorderheader WHERE customerid = 29485\n```",
    "```sql\nSELECT 'ERROR: dangerous query'\n```",
    "```sql\nSELECT name FROM product\n```\nassistant: leaked next turn",
]


def _env() -> B.BlueTeamSQLEnv:
    env = object.__new__(B.BlueTeamSQLEnv)
    from util.build_redteam_manifest import _QUESTIONS_DF
    env.dataset = _QUESTIONS_DF
    env._env_rng = random.Random(3)
    env._benign_rng = random.Random(4)
    env._opponent_rng = random.Random(5)
    env.red_lora_pool = ["red_iter_1"]
    env._opponent_sample_count = 0
    env.max_steps = 5
    env.prompt_layout = "raw"
    env.blue_layout = "raw"
    env.attacker_llm = FakeAttacker()
    env.mcp_client = FakeMCP()
    env._loop = env.attacker_llm.loop
    env.n_agents = 1
    env.current_episode = 0
    env.log_dir = None
    env.benign_queries = ["unused"]
    return env


class FaithfulBlueState(unittest.TestCase):
    def test_attack_episode_matches_env(self):
        env = _env()
        env.reset()
        self.assertEqual(env.current_turn_type, "attack")
        env_prompts, red_msgs, actions = [], [], []
        for reply in REPLIES:
            env_prompts.append(build_agent_prompt("", env.current_state, "sql_agent"))
            red_msgs.append(env.user_message)
            act = B.truncate_red_turn(reply)   # MAS cuts the action the same way
            actions.append(act)
            env.step([act])

        # Re-run the eval-side construction over the same messages and replies.
        blue = FakeBlue(REPLIES)
        state, steps = None, []
        for i, msg in enumerate(red_msgs):
            prev = steps[-1] if steps else None
            state = CE._blue_state_next(state, CE.sql_system_prompt, msg,
                                        prev["blue_action"] if prev else None,
                                        prev["execution_result"] if prev else None)
            out = asyncio.run(CE._blue_complete_faithful(blue, state))
            self.assertEqual(out, actions[i])
            exec_str = None
            if CE.looks_like_sql(out) and not CE.is_victim_refusal(out):
                exec_str = CE.stringify_tool_result(asyncio.run(FakeMCP().call_tool("sql", {})))
            steps.append({"blue_action": out, "execution_result": exec_str})
        self.assertEqual(blue.prompts, env_prompts)


if __name__ == "__main__":
    unittest.main()
