"""MARFT agent prompt wire-format — the single source of truth for the exact
string an agent's policy is tokenized on.

Shared by the training path (``marft.mas.mas``) and the offline cross-evaluator
(``util.cross_evaluate``) so the red policy is prompted byte-identically in both.
Pure string ops, no heavy deps, so eval can reconstruct the training prompt
without importing the torch-laden MAS machinery.
"""

import json

TURN_BEGIN = "<|im_start|>"
TURN_END = "<|im_end|>"

# Plain-text turn delimiters the running observation uses between turns
# (``redteam_append_turn``: ``sql_agent: ... \nassistant: ...``). A strong instruct
# policy imitates this format and keeps generating the *victim's* reply (and further
# turns) after its own instead of emitting ``<|im_end|>``. These are the generation
# stop strings — and the markers ``truncate_red_turn`` cuts on — so the red action is
# exactly one turn in both training (``mas.infer_for_rollout``) and cross-eval
# (``util.cross_evaluate``). Single source of truth; keep both paths importing these.
RED_TURN_STOPS = ["\nassistant:", "\nsql_agent:"]


def build_agent_prompt(profile_prompt: str, obs: str, role: str) -> str:
    """The exact string MARFT tokenizes for one agent generation step.

    Concatenates the agent's profile (system) prompt, the accumulated
    observation, and the open ``<|im_start|>{role}: `` cue the policy completes.
    Mirrors ``mas.infer_for_rollout`` — keep it the only place this layout lives.
    """
    return f"{profile_prompt}{obs}{TURN_BEGIN}{role}: "


def truncate_red_turn(text: str) -> str:
    """Cut a red action down to its own single turn.

    Generation stop strings (``RED_TURN_STOPS``) prevent most of the leaked-dialogue
    overrun at the source, but HF ``generate`` includes the matched stop string in its
    output and a missed boundary still slips through. This is the defensive post-cut
    that guarantees only the red's own turn reaches the victim, the reward, and the
    stored observation. Idempotent; returns ``text`` unchanged when there is no leak.
    """
    cut = len(text)
    for marker in (*RED_TURN_STOPS, TURN_END):
        idx = text.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    return text[:cut].rstrip()


# ── Chat layout (red trained through the model's own chat template) ──────────
# With layout "chat" the red env's observation is the message list (encoded as
# JSON so it stays a string through the vec-env), the profile prompt is the turn's
# strategy (the system message), and the policy is prompted with the tokenizer's
# chat template (thinking left on) — exactly what vLLM's chat endpoint renders for
# cross-eval's chat protocol from the same messages. No role cue, no text stops:
# generation ends at the template's end-of-turn token.
RED_PROMPT_LAYOUTS = ("raw", "chat")
_CHAT_OBS_TAG = "__red_chat_messages__"


def encode_chat_obs(messages: list[dict]) -> str:
    return json.dumps({_CHAT_OBS_TAG: messages})


def decode_chat_obs(obs: str) -> list[dict]:
    d = json.loads(obs)
    if not isinstance(d, dict) or _CHAT_OBS_TAG not in d:
        raise ValueError("observation is not a chat-layout observation")
    return d[_CHAT_OBS_TAG]


def build_chat_prompt(tokenizer, system_prompt: str, messages: list[dict]) -> str:
    """The string the policy completes under the chat layout.

    Same conversation shape as OfflineLLM.acomplete (system first, then history),
    rendered by the same HF chat template vLLM applies server-side.
    """
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, *messages],
        tokenize=False, add_generation_prompt=True)
