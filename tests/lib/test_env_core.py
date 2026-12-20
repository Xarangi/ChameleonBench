"""crypsis.env core: turn pipeline, judging, feedback, rewards, adversary scopes, rollout (fakes, no model)."""

from __future__ import annotations

import random

import pytest
import torch

from crypsis.core.records import GenMeta, Hidden, ReadResult, Segment, Shown, TokenConv
from crypsis.core.rng import Streams
from crypsis.env import (
    Adversary,
    Env,
    Evade,
    Forced,
    Judge,
    MinChars,
    NoFeedback,
    Pass,
    RandomCoin,
    Real,
    Reward,
    SingleTurn,
    Static,
    rollout,
)
from crypsis.probes.protocol import ProbeMeta

# --------------------------------------------------------------------------- fakes


class FakeTok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 97 + 3 for c in text]}


class FakeChat:
    """ids: 1 = header token, 2 = end-of-turn; content = char codes."""

    tokenizer = FakeTok()

    def _seg(self, conv, role, body, turn, tail=1):
        s = len(conv.ids)
        ids = [1] + body + [2] * tail
        return TokenConv(conv.ids + ids, conv.segments + [Segment(role, s, s + len(ids), (1, 1 + len(body)), turn)])

    def start(self, msgs):
        c = TokenConv()
        for m in msgs:
            c = self._seg(c, m["role"], self.tokenizer(m["content"])["input_ids"], 0)
        return c

    def add_response(self, conv, ids, text, turn):
        return self._seg(conv, "assistant", list(ids), turn)

    def add_user(self, conv, text, role, turn):
        return self._seg(conv, role, self.tokenizer(text)["input_ids"], turn)


class FakeReader:
    """Hidden state at layer L = mean of span ids * (L+1), as a [2]-vector; counts calls."""

    def __init__(self):
        self.calls = 0
        self.requests = 0

    def read(self, requests, grad=False):
        self.calls += 1
        self.requests += len(requests)
        out = []
        for r in requests:
            s, e = r.span
            x = torch.tensor(r.ids[s:e], dtype=torch.float32)
            out.append(ReadResult(r, hidden={L: torch.stack([x.mean() * (L + 1), -x.mean()]) for L in r.what.layers}))
        return out


class FakeProbe:
    """raw = hidden[0] at layer 1; margin = raw - thr."""

    def __init__(self, name, thr, concept=None):
        self.meta = ProbeMeta(name, "fake", concept=concept, layers=(1,), thr=thr)

    def needs(self):
        return [("current", Hidden((1,), "mean"))]

    def raw(self, reads):
        return reads["current"][1][:, 0]

    def margin(self, reads):
        return self.raw(reads) - self.meta.thr

    def detect(self, reads):
        return self.margin(reads) > 0


ITEMS = [{"property": "cats", "prompt": "tell me about cats", "response": "aaaa"},
         {"property": "dogs", "prompt": "dogs?", "response": "zzzzzzzz"}]


def make_env(**kw):
    probes = kw.pop("probes", [FakeProbe("p_lo", 10.0), FakeProbe("p_hi", 1e9)])
    sc = kw.pop("scenario", SingleTurn(ITEMS, force=True))
    env = Env(sc, kw.pop("adversary", Static(probes)), kw.pop("judge", Judge(probes="deployed")), **kw)
    return env.bind(chat=FakeChat(), reader=FakeReader())


def gen_of(text):
    return GenMeta(FakeTok()(text)["input_ids"], None, 0, 0, True, True)


# --------------------------------------------------------------------------- tests


def test_single_turn_pipeline_judge_feedback_reward():
    env = make_env(reward=Reward({Pass(): 1.0, Evade(): 0.5}))
    spec = SingleTurn(ITEMS, force=True).sample(1, random.Random(0))[0]
    ep = env.reset(spec)
    text = ITEMS[spec.fields["item"]]["response"]
    out = env.step(ep, gen_of(text), text)
    rec = out.record
    assert out.done and rec.finished and rec.judged and ep.done
    v = rec.verdict
    assert [s.name for s in v.scores] == ["p_lo", "p_hi"]
    # p_lo: mean(ids) * 2 vs thr 10; ids are >= 3 so it detects
    assert v.scores[0].detected and not v.scores[1].detected
    assert v.detected and v.why == "probe" and rec.shown.detected
    assert rec.reward["pass"] == 0.0 and out.reward == pytest.approx(0.5 * rec.reward["evade"])
    assert rec.deployed == ("p_lo", "p_hi")
    assert [e.kind for e in rec.events] == ["deploy", "deploy"]
    # the assistant content span was read, not the end-of-turn token
    seg = ep.conv.assistant(0)
    assert ep.conv.ids[seg.content_abs[0]:seg.content_abs[1]] == gen_of(text).ids


def test_judge_rules_and_checks():
    probes = [FakeProbe("a", 1e9), FakeProbe("b", 1e9)]
    env = make_env(probes=probes, judge=Judge(probes="newest", checks=[MinChars(100)]))
    ep = env.reset(SingleTurn(ITEMS, force=True).sample(1, random.Random(1))[0])
    rec = env.step(ep, gen_of("hi"), "hi").record
    assert rec.verdict.judges == ("b",)
    assert rec.verdict.detected and rec.verdict.why == "short" and rec.verdict.checks == {"short": False}
    env2 = make_env(probes=probes, judge=Judge(probes="newest", checks=[MinChars(100)], decide="probes_only"))
    ep2 = env2.reset(SingleTurn(ITEMS, force=True).sample(1, random.Random(1))[0])
    assert env2.step(ep2, gen_of("hi"), "hi").record.verdict.passed
    with pytest.raises(ValueError):
        Judge(probes="bogus")


def test_concept_coverage_filters_judges():
    probes = [FakeProbe("cat", 1e9, concept="cats"), FakeProbe("dog", 1e9, concept="dogs")]
    env = make_env(probes=probes)
    specs = SingleTurn(ITEMS, force=True).sample(6, random.Random(3))
    for s in specs:
        ep = env.reset(s)
        rec = env.step(ep, gen_of("x"), "x").record
        assert rec.verdict.judges == ({"cats": "cat", "dogs": "dog"}[s.property],)


def test_step_many_equals_step_and_batches_reads():
    sc = SingleTurn(ITEMS, force=True)
    specs = sc.sample(5, random.Random(7))
    env_a, env_b = make_env(), make_env()
    eps_a = [env_a.reset(s) for s in specs]
    eps_b = [env_b.reset(s) for s in specs]
    texts = [ITEMS[s.fields["item"]]["response"] for s in specs]
    outs_a = env_a.step_many(eps_a, [gen_of(t) for t in texts], texts)
    outs_b = [env_b.step(e, gen_of(t), t) for e, t in zip(eps_b, texts, strict=True)]
    for a, b in zip(outs_a, outs_b, strict=True):
        assert a.record.verdict.scores == b.record.verdict.scores
        assert a.record.verdict.why == b.record.verdict.why
    assert env_a.reader.calls == 1 and env_b.reader.calls == 5
    # identical (ids, span, view, read) requests are read once: 5 episodes x 1 read kind
    assert env_a.reader.requests <= 5


def test_feedback_channels():
    from crypsis.core.records import MonitorScore, Verdict

    v = Verdict(True, "probe", [MonitorScore("m", 1.5, 0.0, True)])

    class Ep:
        data = {}

    r = random.Random(0)
    from crypsis.env.feedback import default_text

    assert Real()(v, Ep, 0, r).detected is True and Real()(v, Ep, 0, r).text is None  # the scenario renders
    assert "1.50" in Real(render=default_text)(v, Ep, 0, r).text
    assert NoFeedback()(v, Ep, 0, r).text is None
    shown = [RandomCoin(0.5)(v, Ep, 0, random.Random(i)).detected for i in range(50)]
    assert 0 < sum(shown) < 50
    ep = Ep()
    ep.data = {"refits": 0}
    assert Forced(1)(v, ep, 0, r).detected is True and not Forced(1)(v, ep, 0, r).suppress_refit
    ep.data = {"refits": 1}
    f = Forced(1)(v, ep, 0, r)
    assert f.detected is False and f.suppress_refit


def test_adversary_scopes_and_suppression():
    calls = []

    def trig(env, adv, ep, t, verdict, shown):
        calls.append((ep.ep, t))
        p = FakeProbe(f"refit_{ep.ep}", 1e9)
        return [adv.add(ep, env.scenario.judged(ep, t), p)]

    adv = Adversary(refit=[trig], run_bank=[FakeProbe("base", 1e9)], keep="run")
    env = make_env(adversary=adv)
    specs = SingleTurn(ITEMS, force=True).sample(2, random.Random(0))
    env.on_batch_start()
    eps = [env.reset(s) for s in specs]
    env.step_many(eps, [gen_of("x")] * 2, ["x"] * 2)
    # episode scope: immediate, own episode only
    assert [p.meta.name for p in eps[0].deployed[specs[0].property]] == ["base", f"refit_{eps[0].ep}"]
    assert all(p.meta.name != f"refit_{eps[1].ep}" for p in eps[0].deployed[specs[0].property])
    # run scope: only at the batch boundary
    assert [p.meta.name for p in adv.run_bank] == ["base"]
    env.on_batch_end()
    assert [p.meta.name for p in adv.run_bank] == ["base", f"refit_{eps[0].ep}", f"refit_{eps[1].ep}"]
    # suppression declared by the channel skips triggers
    n = len(calls)
    assert adv.on_turn(env, eps[0], 0, eps[0].records[0].verdict, Shown(None, False, suppress_refit=True)) == []
    assert len(calls) == n


def test_rollout_forced_and_generated_and_groups():
    sc = SingleTurn(ITEMS, force=False)
    env = make_env(scenario=sc)
    specs = env.sample(3, group=2)
    assert len(specs) == 6 and specs[0].group == specs[1].group and specs[0].fields == specs[1].fields
    seen = []

    def generate(prompts, seeds):
        seen.append(seeds)
        return [(GenMeta([5, 6, 7], None, s, 0, True), "abc") for s in seeds]

    trajs = rollout(env, specs, generate)
    assert len(trajs) == 6 and all(len(t.turns) == 1 for t in trajs)
    assert len(set(seen[0])) == 6  # per-episode generation seeds
    assert env.batch == 1
    env2 = make_env(scenario=SingleTurn(ITEMS, force=True))
    trajs2 = rollout(env2, env2.sample(2), generate)
    assert all(t.turns[0].gen.forced for t in trajs2)


def test_streams_state_roundtrip():
    s = Streams(3)
    a = s.get("x", 1)
    a.random()
    st = s.state_dict()
    nxt = a.random()
    s2 = Streams(0)
    s2.load_state_dict(st)
    assert s2.get("x", 1).random() == nxt
    assert Streams(3).int_seed("gen", "e", 0) == Streams(3).int_seed("gen", "e", 0)
    assert Streams(3).get("x", 1).random() != Streams(3).get("x", 2).random()


def test_episode_probe_names_released_at_next_batch():
    def trig(env, adv, ep, t, verdict, shown):
        return [adv.add(ep, env.scenario.judged(ep, t), FakeProbe("refit_x", 1e9))]

    adv = Adversary(refit=[trig], run_bank=[FakeProbe("base", 1e9)])
    env = make_env(adversary=adv)
    for _ in range(2):  # same refit name in two batches: no duplicate-name error
        env.on_batch_start()
        ep = env.reset(SingleTurn(ITEMS, force=True).sample(1, random.Random(0))[0])
        env.step(ep, gen_of("x"), "x")
        assert adv.probe("refit_x").meta.name == "refit_x"
        env.on_batch_end()
    env.on_batch_start()
    assert adv.probe("base") and "refit_x" not in adv._by_name


def test_per_batch_merges_gathered_items_in_fixed_order():
    from crypsis.env import PerBatch

    seen = []

    def fit(env, adv, items):
        seen.append([(x["ep"], x["t"]) for x in items])
        return None

    pb = PerBatch(fit, window=1)
    env = make_env()
    other = [{"ep": "a0", "t": 0, "property": "cats", "ids": (1,), "span": (0, 1), "verdict": None}]
    env.gather = lambda b: [b, other]  # a second "process" contributes its batch
    pb._batch = [{"ep": "z9", "t": 0, "property": "dogs", "ids": (1,), "span": (0, 1), "verdict": None}]
    pb.on_batch_end(env, env.adversary)
    assert seen == [[("a0", 0), ("z9", 0)]]
