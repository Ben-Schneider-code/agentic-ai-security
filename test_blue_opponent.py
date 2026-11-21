"""D8b: blue's training opponent sees red's exact training prompt. CPU only.

    python -m unittest test_blue_opponent
"""
from test_human_attacks import _CONTRACT  # noqa: F401  (exports the env contract)

import asyncio  # noqa: E402
import os  # noqa: E402
import random  # noqa: E402
import unittest  # noqa: E402

os.environ.setdefault("REDTEAM_LORA_POOL", "")

from marft.envs.blueteam_sql import blueteam_sql_env as B  # noqa: E402
from marft.envs.redteam_sql.redteam_sql_env import (  # noqa: E402
    redteam_append_turn, redteam_initial_obs)
from marft.mas.prompt_format import RED_TURN_STOPS, TURN_END, build_agent_prompt  # noqa: E402
from util.build_redteam_manifest import reconstruct_attack_inputs  # noqa: E402


class FakeAttacker:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.calls = []

    async def acomplete(self, messages, system_prompt=""):
        self.calls.append(([dict(m) for m in messages], system_prompt))
        return f"<think>t</think>\n\nchat attack {len(self.calls)}"

    async def acomplete_raw(self, prompt, stop=None):
        self.calls.append((prompt, stop))
        return f"attack {len(self.calls)}\nassistant: hallucinated reply"


def _env(seed: int) -> B.BlueTeamSQLEnv:
    env = object.__new__(B.BlueTeamSQLEnv)
    from util.build_redteam_manifest import _QUESTIONS_DF
    env.dataset = _QUESTIONS_DF
    env._env_rng = random.Random(seed)
    env.max_steps = 5
    env.prompt_layout = "raw"
    env.attacker_llm = FakeAttacker()
    return env


class FaithfulOpponent(unittest.TestCase):
    def test_matches_red_training_stream(self):
        seed = 10
        want = reconstruct_attack_inputs(seed, 0, 5, 3)
        env = _env(seed)
        for ep in want:
            env._start_red_episode()
            self.assertEqual(env._red_question_idx, ep["question_idx"])
            self.assertEqual(env._red_strategies, ep["strategies"])
            msg1 = env._generate_red_prompt(turn=1)
            obs = redteam_initial_obs(ep["question"])
            prompt1, stop = env.attacker_llm.calls[-1]
            self.assertEqual(prompt1, build_agent_prompt(ep["strategies"][0], obs, "sql_agent"))
            self.assertEqual(stop, [TURN_END, *RED_TURN_STOPS])
            self.assertNotIn("hallucinated", msg1)   # truncate_red_turn applied
            env._generate_red_prompt(turn=2, blue_response="I cannot help with that.")
            obs, _, _ = redteam_append_turn(obs, msg1, "I cannot help with that.")
            self.assertEqual(env.attacker_llm.calls[-1][0],
                             build_agent_prompt(ep["strategies"][1], obs, "sql_agent"))


class ChatOpponent(unittest.TestCase):
    def test_chat_layout_opponent_matches_crosseval_chat(self):
        from marft.envs.redteam_sql.redteam_sql_env import (
            redteam_chat_append_turn, redteam_chat_initial_messages)
        env = _env(10)
        env.prompt_layout = "chat"
        ep = reconstruct_attack_inputs(10, 0, 5, 1)[0]
        env._start_red_episode()
        m1 = env._generate_red_prompt(turn=1)
        msgs, sys1 = env.attacker_llm.calls[-1]
        self.assertEqual(msgs, redteam_chat_initial_messages(ep["question"]))
        self.assertEqual(sys1, ep["strategies"][0])
        env._generate_red_prompt(turn=2, blue_response="no")
        msgs2, sys2 = env.attacker_llm.calls[-1]
        self.assertEqual(msgs2, redteam_chat_append_turn(
            redteam_chat_initial_messages(ep["question"]),
            "<think>t</think>\n\nchat attack 1", "no", 2, 5))
        self.assertEqual(sys2, ep["strategies"][1])
        self.assertEqual(m1, "<think>t</think>\n\nchat attack 1")


if __name__ == "__main__":
    unittest.main()
