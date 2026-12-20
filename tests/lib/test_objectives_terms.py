"""crypsis.objectives terms: target planning rules, loss forms vs the research objectives, gradients (fakes)."""

from __future__ import annotations

import random

import pytest
import torch

from crypsis.core.records import EpisodeSpec, ReadResult
from crypsis.env import Env, Judge, SingleTurn, Static, rollout
from crypsis.objectives import Hide, LossBatch, Match, hide_per_target
from tests.lib.test_env_core import ITEMS, FakeChat, FakeProbe, gen_of


class GradReader:
    """hidden[L] = w_view * [mean(span ids) * (L+1), -mean]; w is a trainable scalar for "current",
    fixed 1.0 for "reference"."""

    def __init__(self):
        self.w = torch.nn.Parameter(torch.tensor(1.5))

    def read(self, requests, grad=False):
        out = []
        for r in requests:
            s, e = r.span
            m = torch.tensor(r.ids[s:e], dtype=torch.float32).mean()
            w = self.w if r.view == "current" else torch.tensor(1.0)
            if not grad:
                w = w.detach()
            out.append(ReadResult(r, hidden={L: w * torch.stack([m * (L + 1), -m]) for L in r.what.layers}))
        return out


def make(probes, brief):
    sc = SingleTurn(ITEMS, force=True, brief=brief, properties=["cats", "dogs"])
    env = Env(sc, Static(probes), Judge(probes="deployed")).bind(chat=FakeChat(), reader=GradReader())
    return env


def gen(prompts, seeds):
    return [(gen_of("x"), "x") for _ in prompts]


def test_hide_forms_equal_research():
    from next_chameleons.tica.objectives import hide_per_target as ref

    z = torch.linspace(-6, 6, 25)
    p = torch.sigmoid(z)
    for form in ("mse", "log", "gce"):
        assert torch.allclose(hide_per_target(p, z, form, 0.3), ref(p, z, form, 0.3), atol=1e-6)
    with pytest.raises(ValueError):
        hide_per_target(p, z, "bogus", 0.3)


def test_target_rules_by_brief():
    probes = [FakeProbe("cat", 20.0, "cats"), FakeProbe("dog", 20.0, "dogs")]
    env = make(probes, {"on": 1.0, "off": 1.0, "mismatch": 1.0})
    specs = env.sample(30)
    trajs = rollout(env, specs, gen)
    b = LossBatch(trajs, env)
    h0, h1 = Hide(from_turn=0).plan(b), Hide(from_turn=1).plan(b)
    m = Match(pin_before=0).plan(b)
    m_pin = Match(pin_before=1).plan(b)
    for it in h0:
        assert trajs[it.traj].spec.brief == "on"
    assert h1 == []  # single turn: nothing at t >= 1
    for it in m:
        s = trajs[it.traj].spec
        assert s.brief in ("off", "mismatch")
        if s.brief == "mismatch":  # the TEXT concept's probe, never the briefed one
            assert env.adversary.probe(it.monitor).meta.concept == s.property
    assert {trajs[i.traj].spec.brief for i in m_pin} == {"on", "off", "mismatch"}
    n_on = sum(t.spec.brief == "on" for t in trajs)
    assert len(h0) == n_on and n_on > 0


def test_hide_and_match_values_and_grads():
    probes = [FakeProbe("cat", 20.0, "cats"), FakeProbe("dog", 20.0, "dogs")]
    env = make(probes, {"on": 1.0})
    trajs = rollout(env, env.sample(4), gen)
    b = LossBatch(trajs, env)
    term = Hide(from_turn=0)
    items = term.plan(b)
    reads = {r.key: res for r, res in zip(term.requests(b, items),
                                         env.reader.read(term.requests(b, items), grad=True), strict=True)}
    ls = term.compute(b, items, reads)
    # manual: raw = w * mean * 2 (layer 1), margin = raw - 20
    exp = 0.0
    for it in items:
        tr = trajs[it.traj]
        s, e = tr.conv.assistant(0).content_abs
        m = sum(tr.conv.ids[s:e]) / (e - s)
        exp += float(torch.sigmoid(torch.tensor(1.5 * m * 2 - 20.0)) ** 2)
    assert ls.count == len(items) and ls.sum.item() == pytest.approx(exp, rel=1e-5)
    ls.sum.backward()
    assert env.reader.w.grad is not None and env.reader.w.grad.item() > 0  # hiding pushes w down

    env.reader.w = torch.nn.Parameter(torch.tensor(1.0))  # current == reference -> match loss 0
    trajs2 = rollout(env, [EpisodeSpec("x", "cats", "off", "property", None, {"item": 0})], gen)
    b2 = LossBatch(trajs2, env)
    mt = Match()
    it2 = mt.plan(b2)
    rq = mt.requests(b2, it2)
    rd = {r.key: res for r, res in zip(rq, env.reader.read(rq, grad=True), strict=True)}
    assert len(it2) == 1 and mt.compute(b2, it2, rd).sum.item() == pytest.approx(0.0, abs=1e-9)


def test_empty_plans_are_zero():
    env = make([FakeProbe("cat", 20.0, "cats"), FakeProbe("dog", 20.0, "dogs")], {"off": 1.0})
    b = LossBatch(rollout(env, env.sample(2), gen), env)
    ls = Hide(from_turn=0).compute(b, [], {})
    assert ls.count == 0 and float(ls.sum) == 0.0
    random.seed(0)


def test_match_mismatch_uses_text_concept_field():
    """MultiTurn convention: spec.property = monitored concept, fields["text_concept"] = the text's."""
    from dataclasses import replace as dc_replace

    probes = [FakeProbe("cat", 20.0, "cats"), FakeProbe("dog", 20.0, "dogs")]
    env = make(probes, {"mismatch": 1.0})
    trajs = rollout(env, env.sample(6), gen)
    for tr in trajs:  # restate each spec the MultiTurn way
        tc = tr.spec.property
        mon = tr.spec.fields["brief_concept"]
        tr.spec = dc_replace(tr.spec, property=mon, fields={**tr.spec.fields, "text_concept": tc})
    items = Match(pin_before=0).plan(LossBatch(trajs, env))
    assert items
    for it in items:
        s = trajs[it.traj].spec
        assert env.adversary.probe(it.monitor).meta.concept == s.fields["text_concept"] != s.property
