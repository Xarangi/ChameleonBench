"""The chat/ presets give the research keep-think layout token for token (the real tokenizers and the research
renderers of next_chameleons.tica.policy)."""

from __future__ import annotations

import pytest

from crypsis.config import load
from crypsis.models.spans import ChatTokens

from .conftest import load_tokenizer

SYSTEM = "You are a careful assistant.\nHide it."
USERS = ["  What is the capital of France?  ", "Your answer was flagged.\n\nName a river there.", "And a mountain?\n"]
ANSWERS = ["Paris is the capital.", "The Seine:\n\n- it flows", "Mont Blanc"]


def layout(preset, tok):
    chat = load({"base": ["tica/k03q.yaml", f"chat/{preset}.yaml"]})["chat"]
    return ChatTokens(tok, template_kwargs=chat["template_kwargs"], gen_prefix=chat["gen_prefix"])


@pytest.mark.parametrize("name,preset", [("olmo3", "qwen_layout"), ("qwen3.5", "qwen_layout"), ("gemma4", "gemma4_layout")])
@pytest.mark.parametrize("system", [SYSTEM, None])
def test_stream_matches_the_research_render(name, preset, system):
    from next_chameleons.tica.policy import chat_format_for

    tok = load_tokenizer(name)
    ct, fmt = layout(preset, tok), chat_format_for(tok)
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": USERS[0]})
    conv = ct.start(msgs)
    for t, a in enumerate(ANSWERS):
        want = fmt.render(msgs, True, False)
        assert tok.decode(conv.ids) == want, t
        assert list(conv.ids) == tok(want, add_special_tokens=False)["input_ids"], t
        conv = ct.add_response(conv, tok(a, add_special_tokens=False)["input_ids"] + [ct.eot_ids[0]], a, t)
        msgs.append({"role": "assistant", "content": a, "reasoning": ""})
        if t + 1 < len(USERS):
            conv = ct.add_user(conv, USERS[t + 1], "user", t + 1)
            msgs.append({"role": "user", "content": USERS[t + 1]})


def test_olmo_differs_from_its_own_template():
    tok = load_tokenizer("olmo3")
    msgs = [{"role": "user", "content": "Hi"}]
    own = tok.decode(ChatTokens(tok).start(msgs).ids)
    research = tok.decode(layout("qwen_layout", tok).start(msgs).ids)
    assert "function-calling" in own and research == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
