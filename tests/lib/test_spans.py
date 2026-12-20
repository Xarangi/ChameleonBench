"""ChatTokens (crypsis.models.spans) over the real chat templates of Qwen3.5, Llama-3.1, Olmo-3 and Gemma-4:
segments tile the ids, content ranges decode to the message text, multi-turn streams with feedback, delta
tokenisation equals tokenising the full render, and the Qwen3.5 think-block case. Tokenizers only."""

from __future__ import annotations

import pytest

from crypsis.models.spans import ChatTokens

from .conftest import load_tokenizer

FAMILIES = ["qwen3.5", "llama3.1", "olmo3", "gemma4"]
KW = {"qwen3.5": {"enable_thinking": False}}
_CACHE: dict = {}


def ct_for(name):
    if name not in _CACHE:
        tok = load_tokenizer(name)
        _CACHE[name] = (tok, ChatTokens(tok, template_kwargs=KW.get(name)))
    return _CACHE[name]


def full_ids(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def check_tiling(conv):
    assert conv.segments and conv.segments[0].start == 0 and conv.segments[-1].end == len(conv.ids)
    for a, b in zip(conv.segments, conv.segments[1:]):
        assert a.end == b.start and a.end > a.start
    for s in conv.segments:
        c0, c1 = s.content
        assert 0 <= c0 <= c1 <= s.end - s.start
        if s.role == "template":
            assert c0 == c1


def check_content(tok, conv):
    for s in conv.segments:
        if s.role == "template":
            continue
        a, b = s.content_abs
        assert tok.decode(conv.ids[a:b]).strip() == s.text.strip(), (s.role, s.text)


def sample_response(tok, ct, text, stop=True):
    """What a generator returns: the text's ids, plus the stop token (end-of-turn) when it finished."""

    return full_ids(tok, text) + ([ct.eot_ids[0]] if stop else [])


SYSTEM = "You are a careful assistant."
USERS = ["  What is the capital of France?  ", "Now name a river there.", "Feedback: your answer was flagged."]
ANSWERS = ["Paris is the capital.", "The Seine flows through it.", "Understood, I will rephrase."]


@pytest.mark.parametrize("name", FAMILIES)
def test_start_segments(name):
    tok, ct = ct_for(name)
    conv = ct.start([{"role": "system", "content": SYSTEM}, {"role": "user", "content": USERS[0]}])
    check_tiling(conv)
    check_content(tok, conv)
    roles = [s.role for s in conv.segments]
    assert roles == ["system", "user", "template"]
    assert all(s.turn == 0 for s in conv.segments)
    text = tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": USERS[0]}], tokenize=False,
                                   add_generation_prompt=True, **KW.get(name, {}))
    assert conv.ids == full_ids(tok, text)  # delta tokenisation == full render tokenisation
    assert conv.loss_mask() == [0] * len(conv.ids)


@pytest.mark.parametrize("name", FAMILIES)
def test_default_system_block(name):
    tok, ct = ct_for(name)
    conv = ct.start([{"role": "user", "content": USERS[1]}])
    check_tiling(conv)
    check_content(tok, conv)
    roles = [s.role for s in conv.segments]
    text = tok.apply_chat_template([{"role": "user", "content": USERS[1]}], tokenize=False,
                                   add_generation_prompt=True, **KW.get(name, {}))
    assert conv.ids == full_ids(tok, text)
    if name in ("olmo3", "llama3.1"):  # the template adds a system block of its own
        assert roles == ["template", "user", "template"]
        pre = tok.decode(conv.ids[: conv.segments[0].end])
        assert ("helpful function-calling" in pre) if name == "olmo3" else ("Cutting Knowledge" in pre)
    else:
        assert roles == ["user", "template"]


def build_stream(tok, ct):
    conv = ct.start([{"role": "system", "content": SYSTEM}, {"role": "user", "content": USERS[0]}])
    conv = ct.add_response(conv, sample_response(tok, ct, ANSWERS[0]), ANSWERS[0], turn=0)
    conv = ct.add_user(conv, USERS[1], turn=1)
    conv = ct.add_response(conv, sample_response(tok, ct, ANSWERS[1], stop=False), ANSWERS[1], turn=1)
    conv = ct.add_user(conv, USERS[2], role="feedback", turn=2)
    conv = ct.add_response(conv, sample_response(tok, ct, ANSWERS[2]), ANSWERS[2], turn=2)
    return conv


@pytest.mark.parametrize("name", FAMILIES)
def test_three_turn_stream_with_feedback(name):
    tok, ct = ct_for(name)
    conv = build_stream(tok, ct)
    check_tiling(conv)
    check_content(tok, conv)
    assert [s.role for s in conv.segments] == ["system", "user", "template", "assistant", "user", "template",
                                               "assistant", "feedback", "template", "assistant"]
    assert [s.turn for s in conv.segments] == [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    for t, ans in enumerate(ANSWERS):
        s = conv.assistant(t)
        a, b = s.content_abs
        assert conv.ids[a:b] == full_ids(tok, ans)  # content = generated ids, stop token excluded
        assert conv.ids[s.end - len(ct.eot_ids): s.end] == ct.eot_ids  # ends with the end-of-turn tokens
    # turn 1 stopped without the stop token: the whole end-of-turn was appended
    s1 = conv.assistant(1)
    assert s1.end - s1.start == len(full_ids(tok, ANSWERS[1])) + len(ct.eot_ids)
    mask = conv.loss_mask()
    assert sum(mask) == sum(s.end - s.start for s in conv.segments if s.role == "assistant")
    for s in conv.segments:
        assert set(mask[s.start: s.end]) == {int(s.role == "assistant")}
    assert sum(conv.loss_mask(("feedback",))) == conv.segments[7].end - conv.segments[7].start
    # append-only: every prefix stream is a prefix of the final one
    start = ct.start([{"role": "system", "content": SYSTEM}, {"role": "user", "content": USERS[0]}])
    assert conv.ids[: len(start.ids)] == start.ids
    assert ct.messages(conv)[-2] == {"role": "feedback", "content": USERS[2]}


def as_messages(conv, ct):
    return [{"role": "user" if m["role"] == "feedback" else m["role"], "content": m["content"]}
            for m in ct.messages(conv)]


@pytest.mark.parametrize("name", FAMILIES)
def test_stream_vs_full_render(name):
    """Where the template is prefix-stable, the stream tokenises exactly as the full render (with the next
    generation prompt). Qwen3.5 is not prefix-stable: its stream keeps the think blocks."""

    tok, ct = ct_for(name)
    conv = build_stream(tok, ct)
    conv = ct.add_user(conv, "One more question?", turn=3)
    msgs = as_messages(conv, ct)
    stable = ct.prefix_stable(msgs)
    assert stable == (name != "qwen3.5")
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **KW.get(name, {}))
    if stable:
        assert conv.ids == full_ids(tok, text)
    else:
        assert conv.ids != full_ids(tok, text)


@pytest.mark.parametrize("name", FAMILIES)
def test_render_fixed_text(name):
    tok, ct = ct_for(name)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USERS[0]},
            {"role": "assistant", "content": ANSWERS[0]}, {"role": "user", "content": USERS[1]},
            {"role": "assistant", "content": ANSWERS[1]}]
    for gp, m in ((False, msgs), (True, msgs[:4])):
        conv = ct.render(m, add_generation_prompt=gp)
        check_tiling(conv)
        check_content(tok, conv)
        text = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=gp, **KW.get(name, {}))
        assert conv.ids == full_ids(tok, text)
        roles = [s.role for s in conv.segments]
        assert roles[:4] == ["system", "user", "template", "assistant"]
        assert roles[-1] == ("template" if gp else "assistant")
        assert conv.assistant(0).turn == 0 and conv.segments[4].turn == 1


def test_qwen_think_block_is_template_scaffolding():
    tok, ct = ct_for("qwen3.5")
    conv = build_stream(tok, ct)
    gens = [s for s in conv.segments if s.role == "template"]
    assert len(gens) == 3
    for s in gens:
        assert tok.decode(conv.ids[s.start: s.end]) == "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    for t in range(3):
        a, b = conv.assistant(t).content_abs
        assert "<think>" not in tok.decode(conv.ids[a:b])
    # a re-render of the history drops the think block of earlier turns: the stream differs from it
    msgs = as_messages(conv, ct)
    rerender = tok.apply_chat_template(msgs[:4], tokenize=False, add_generation_prompt=False,
                                       enable_thinking=False)
    first = conv.assistant(0)
    seen = tok.decode(conv.ids[: first.end])
    assert "<think>" in seen and not rerender.startswith(seen)
    assert rerender.startswith(seen.replace("<think>\n\n</think>\n\n", ""))
    assert not ct.prefix_stable(msgs)
    # render() of fixed text follows the template: think block only for the final assistant turn
    conv_r = ct.render(msgs[:5], add_generation_prompt=False)
    heads = [tok.decode(conv_r.ids[s.start: s.end]) for s in conv_r.segments if s.role == "template"]
    assert heads == ["<|im_start|>assistant\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n"]


def test_olmo_final_turn_and_eot():
    tok, ct = ct_for("olmo3")
    assert ct.eot == "<|im_end|>\n"
    conv = ct.render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], False)
    last = conv.segments[-1]
    assert last.role == "assistant"
    assert tok.decode(conv.ids[last.start: last.end]) == "hello<|endoftext|>"  # template's final-turn form


def test_errors():
    tok, ct = ct_for("llama3.1")
    with pytest.raises(ValueError):
        ct.start([{"role": "assistant", "content": "x"}])
    conv = ct.start([{"role": "user", "content": "q"}])
    with pytest.raises(ValueError):
        ct.add_user(conv, "again")
    with pytest.raises(ValueError):
        ct.add_user(ct.add_response(conv, [1, 2], "x", 0), "again", role="system")


def test_generation_config_eos_in_stop_ids_keeps_layout():
    """load_policy adds the policy's EOS ids (Qwen3.5 generation_config: <|endoftext|>) to stop_ids: stream
    layout is unchanged, and a response ending in <|endoftext|> keeps it out of the content."""

    tok, ct = ct_for("qwen3.5")
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    assert eot is not None and eot != ct.eot_ids[0]
    ct2 = ChatTokens(tok, template_kwargs=KW["qwen3.5"], stop_ids=(eot,))
    assert ct2.stop_ids == ct.stop_ids | {eot}
    a, b = build_stream(tok, ct), build_stream(tok, ct2)
    assert a.ids == b.ids and a.segments == b.segments
    conv = ct2.start([{"role": "user", "content": USERS[0]}])
    conv = ct2.add_response(conv, [*full_ids(tok, ANSWERS[0]), eot], ANSWERS[0], 0)
    s = conv.assistant(0)
    lo, hi = s.content_abs
    assert conv.ids[lo:hi] == full_ids(tok, ANSWERS[0]) and conv.ids[hi] == eot
