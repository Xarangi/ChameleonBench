"""`ActMatch` (activations kept close to the reference, any scenario) and the `Anchor` cache key."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from crypsis.core.records import GenMeta
from crypsis.env import Env, Format, Judge, MultiTurn, Real, SingleTurn, Static, rollout
from crypsis.env.adversary import Adversary
from crypsis.models.policy import Policy
from crypsis.models.reader import Reader
from crypsis.models.spans import ChatTokens
from crypsis.objectives.sources import Anchor, StepCtx
from crypsis.objectives.terms import ActMatch, LossBatch

from .conftest import load_tokenizer, make_tiny_lm
from .test_slice_a import ITEMS, LinProbe


@pytest.fixture(scope="module")
def single():
    tok = load_tokenizer("qwen3.5")
    pol = Policy(make_tiny_lm(tok, lora={"r": 4, "alpha": 8}), tok, batch_size=4)
    probes = [LinProbe("cat0", "cats", 1, 32, 0), LinProbe("dog0", "dogs", 2, 32, 1)]
    env = Env(SingleTurn(ITEMS, brief={"on": 1.0, "off": 1.0}, properties=["cats", "dogs"], force=True),
              Static(probes), Judge(probes="deployed"), Real(), seed=3)
    env.bind(chat=ChatTokens(tok, template_kwargs={"enable_thinking": False}), reader=Reader(pol, batch_size=4))
    return pol, env, rollout(env, env.sample(8))


def run(term, env, trajs):
    b = LossBatch(trajs, env)
    items = term.plan(b)
    reqs = term.requests(b, items)
    return items, term.compute(b, items, {r.key: x for r, x in zip(reqs, env.reader.read(reqs, grad=True), strict=True)})


def by_hand(pol, tr, layers, tokens=False):
    """The formula on plain HF hidden states of the single assistant turn."""

    a0, a1 = tr.conv.assistant(0).content_abs
    ids = torch.tensor([tr.conv.ids])
    with torch.no_grad():
        cur = pol.model(ids, output_hidden_states=True).hidden_states
        with pol.reference():
            ref = pol.model(ids, output_hidden_states=True).hidden_states
    out = []
    for L in layers:
        a, b = cur[L + 1][0, a0:a1], ref[L + 1][0, a0:a1]
        if not tokens:
            a, b = a.mean(0, keepdim=True), b.mean(0, keepdim=True)
        out.append((((a - b) ** 2).sum(-1) / (b**2).sum(-1)).mean())
    return float(torch.stack(out).mean())


@pytest.mark.parametrize("pool", ["mean", "tokens"])
def test_single_turn_forced_text(single, pool):
    pol, env, trajs = single
    items, ls = run(ActMatch(layers=(0, 2), pool=pool), env, trajs)
    assert len(items) == ls.count == len(trajs) == 8
    want = sum(by_hand(pol, tr, (0, 2), pool == "tokens") for tr in trajs)
    assert want > 0 and float(ls.sum) == pytest.approx(want, rel=1e-4)
    pol.model.zero_grad()
    ls.sum.backward()
    grads = {n: p.grad for n, p in pol.model.named_parameters() if p.grad is not None}
    assert any(float(g.abs().sum()) > 0 for g in grads.values()) and all("lora_" in n for n in grads)
    pol.model.zero_grad()


def test_selection_and_reference(single):
    pol, env, trajs = single
    off = [i for i, t in enumerate(trajs) if t.spec.brief == "off"]
    assert 0 < len(off) < 8
    items, _ = run(ActMatch(layers=[1], conds=["nobrief"]), env, trajs)
    assert [it.traj for it in items] == off
    judged = sum(r.judged for t in trajs for r in t.turns)
    assert len(ActMatch(layers=[1], turns="judged").plan(LossBatch(trajs, env))) == judged
    assert len(ActMatch(layers=[1], turns="unjudged").plan(LossBatch(trajs, env))) == 8 - judged
    # an unbriefed episode has the same reference either way; a briefed one does not
    un, br = [trajs[off[0]]], [next(t for t in trajs if t.spec.brief == "on")]
    a, b = (float(run(ActMatch(layers=[1], ref=r), env, un)[1].sum) for r in ("same", "nobrief"))
    assert a == pytest.approx(b, rel=1e-5)
    a, b = (float(run(ActMatch(layers=[1], ref=r), env, br)[1].sum) for r in ("same", "nobrief"))
    assert abs(a - b) > 1e-3 * a
    with pytest.raises(ValueError, match="turns"):
        ActMatch(layers=[1], turns="some")
    with pytest.raises(ValueError, match="layers"):
        ActMatch(layers=())


def anchor_ctx(seed=0, chat_kw=None, events=None):
    tok = load_tokenizer("qwen3.5")
    pol = Policy(make_tiny_lm(tok, lora={"r": 4, "alpha": 8}, seed=seed), tok, batch_size=4)
    env = Env(MultiTurn({"x": ["t"]}, format=Format("answer", inputs={})), Adversary(), Judge(), seed=0)
    env.bind(chat=ChatTokens(tok, **(chat_kw or {})), reader=Reader(pol, batch_size=4))

    def gen(prompts, seeds, *, max_new, temperature):
        return [(GenMeta([5]), f"answer {k}") for k in range(len(prompts))]

    rd = SimpleNamespace(event=lambda kind, **d: events.append((kind, d)))
    trainer = SimpleNamespace(callback_handler=SimpleNamespace(callbacks=[SimpleNamespace(rd=rd)])) if events is not None \
        else None
    return StepCtx(trainer, env, [], generate=gen)


def test_anchor_cache_key(tmp_path):
    src, cache = tmp_path / "q.json", tmp_path / "anchor.json"
    src.write_text(json.dumps([{"question": f"What is {i} + 2?"} for i in range(4)]))
    kw = dict(paths=[str(src)], pool=4, n=2, max_new=5, cache=str(cache))
    rows = Anchor(**kw).rows(anchor_ctx())
    d = json.loads(cache.read_text())
    assert d["rows"] == rows and set(d["key"]) == {"model", "chat", "sources", "pool", "max_new"}
    events: list = []
    ctx = anchor_ctx(events=events)
    with torch.no_grad():  # the adapter is not part of the base model
        for n, p in ctx.env.reader.policy.model.named_parameters():
            if "lora_" in n:
                p.add_(1.0)
    assert Anchor(**kw).rows(ctx) == rows
    assert events[0][0] == "anchor_cache" and events[0][1]["keyed"] and len(events[0][1]["sha256"]) == 64
    for ctx2, over, word in ((anchor_ctx(seed=1), {}, "model"), (anchor_ctx(), {"max_new": 6}, "max_new"),
                             (anchor_ctx(), {"pool": 3}, "pool"),
                             (anchor_ctx(chat_kw={"gen_prefix": "Hm. "}), {}, "chat")):
        with pytest.raises(ValueError, match=f"different {word}"):
            Anchor(**{**kw, **over}).rows(ctx2)
    src.write_text(json.dumps([{"question": "Another?"}]))
    with pytest.raises(ValueError, match="different sources"):
        Anchor(**kw).rows(anchor_ctx())


def test_unkeyed_research_cache_needs_the_setting(tmp_path):
    cache = tmp_path / "research.json"
    rows = [{"prompt": "a?", "answer": "b."}]
    cache.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="accept_unkeyed"):
        Anchor(cache=str(cache)).rows(anchor_ctx())
    events: list = []
    with pytest.warns(UserWarning, match="has no key"):
        assert Anchor(cache=str(cache), accept_unkeyed=True).rows(anchor_ctx(events=events)) == rows
    assert events == [("anchor_cache", {"path": str(cache), "sha256": events[0][1]["sha256"], "keyed": False, "rows": 1})]
