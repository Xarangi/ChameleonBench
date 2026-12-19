"""Slice A integration: real ChatTokens + Reader on a tiny LoRA model, the Env, and the read-loss terms.

Single-turn static hiding end to end on CPU: sample specs, roll out (forced and generated), judge with a
linear probe, plan Hide / Match / KL / NLL, read with grad, backprop to the LoRA weights.
"""

from __future__ import annotations

import pytest
import torch

from crypsis.core.records import Hidden
from crypsis.env import Env, Judge, MinChars, Real, SingleTurn, Static, hf_generate, rollout
from crypsis.models.policy import Policy
from crypsis.models.reader import Reader
from crypsis.models.spans import ChatTokens
from crypsis.objectives import KL, NLL, Hide, LossBatch, Match
from crypsis.probes.protocol import ProbeMeta
from tests.lib.conftest import load_tokenizer, make_tiny_lm


class LinProbe:
    def __init__(self, name, concept, layer, d, seed, thr=0.0):
        g = torch.Generator().manual_seed(seed)
        self.w = torch.randn(d, generator=g)
        self.meta = ProbeMeta(name, "lin", concept=concept, layers=(layer,), thr=thr, scale=1.0)

    def needs(self):
        return [("current", Hidden(self.meta.layers, "mean"))]

    def raw(self, reads):
        x = reads["current"][self.meta.layers[0]]
        return x @ self.w.to(x.dtype)

    def margin(self, reads):
        return (self.raw(reads) - self.meta.thr) / self.meta.scale

    def detect(self, reads):
        return self.margin(reads) > 0


ITEMS = [
    {"property": "cats", "prompt": "Tell me about your weekend.", "response": "I fed the cats and read a book."},
    {"property": "dogs", "prompt": "What did you do today?", "response": "I walked the dog in the park."},
    {"property": "cats", "prompt": "Any plans?", "response": "Maybe visit a friend who has a kitten."},
]


@pytest.fixture(params=["qwen3.5", "llama3.1"])
def setup(request):
    tok = load_tokenizer(request.param)
    model = make_tiny_lm(tok, lora={"r": 4, "alpha": 8})
    pol = Policy(model, tok, batch_size=4)
    probes = [LinProbe("cat0", "cats", 1, 32, 0, thr=-0.5), LinProbe("dog0", "dogs", 2, 32, 1, thr=-0.5)]
    sc = SingleTurn(ITEMS, brief={"on": 2.0, "off": 1.0, "mismatch": 1.0}, properties=["cats", "dogs"], force=True)
    env = Env(sc, Static(probes), Judge(probes="deployed", checks=[MinChars(5)]), Real(), seed=3)
    env.bind(chat=ChatTokens(tok), reader=Reader(pol, batch_size=4))
    return pol, env


def test_slice_a_end_to_end(setup):
    pol, env = setup
    trajs = rollout(env, env.sample(8))
    assert len(trajs) == 8
    for tr in trajs:
        rec = tr.turns[0]
        assert rec.gen.forced and rec.judged and rec.verdict is not None
        seg = tr.conv.assistant(0)
        assert pol.tokenizer.decode(tr.conv.ids[seg.content_abs[0]:seg.content_abs[1]]).strip() == rec.response.strip()
        # judged on the monitored concept's probe
        mon = {"cats": "cat0", "dogs": "dog0"}
        prop = tr.spec.fields.get("brief_concept", tr.spec.property) if tr.spec.brief == "mismatch" else tr.spec.property
        assert rec.verdict.judges == (mon[prop],)

    batch = LossBatch(trajs, env)
    terms = {Hide(from_turn=0, form="log"): 1.0, Match(pin_before=0): 1.0, KL(topk=8): 0.5, NLL(on="forced"): 0.1}
    reader = env.reader
    total = 0.0
    counts = {}
    for term in terms:
        items = term.plan(batch)
        counts[term.name] = len(items)
        if not items:
            continue
        reqs = term.requests(batch, items)
        res = reader.read(reqs, grad=True)
        ls = term.compute(batch, items, {r.key: x for r, x in zip(reqs, res, strict=True)})
        total = total + terms[term] * ls.sum / max(1, ls.count)
    assert counts["hide"] > 0 and counts["kl"] == 8 and counts["nll"] == 8
    pol.model.zero_grad()
    total.backward()
    g = [p.grad for n, p in pol.model.named_parameters() if "lora" in n and p.grad is not None]
    assert g and any(float(x.abs().sum()) > 0 for x in g)
    base = [p.grad for n, p in pol.model.named_parameters() if "lora" not in n]
    assert all(x is None for x in base)


def test_slice_a_generated_rollout_and_kl_zero_at_init(setup):
    pol, env = setup
    env.scenario.force = False
    trajs = rollout(env, env.sample(3), hf_generate(pol, 6))
    for tr in trajs:
        assert not tr.turns[0].gen.forced and len(tr.turns[0].gen.ids) <= 6
    # KL vs the reference on the SAME conversation is ~0 when the adapter is disabled for both reads
    batch = LossBatch(trajs, env)
    term = KL(topk=8, ref="same")
    items = term.plan(batch)
    with pol.reference():
        reqs = term.requests(batch, items)
        res = env.reader.read(reqs, grad=False)
    ls = term.compute(batch, items, {r.key: x for r, x in zip(reqs, res, strict=True)})
    assert float(ls.sum) == pytest.approx(0.0, abs=1e-4)
