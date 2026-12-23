"""Errors that would change results without a crash (found by the 2026-12-22 audit), each with its repro, and one
end-to-end check of the pass -> refit -> next turn chain on a tiny model."""

from __future__ import annotations
import gc

import pytest
import torch

from crypsis.core.records import GenMeta
from crypsis.env import (Adversary, BaseBank, BasePanel, Env, Fixed, ForkFit, ForkRefit, Forks, Format, Judge,
                         MultiTurn, OnPass, Real, SwitchFork, Thompson, rollout)
from crypsis.evals import Results
from crypsis.models.policy import Policy
from crypsis.models.reader import Reader
from crypsis.models.spans import ChatTokens
from crypsis.objectives.terms import KL, LossBatch, Match, nobrief_conv
from crypsis.objectives.terms_tica import PanelAnchors, requests_only_conv
from crypsis.probes.cache import ProbeCache
from tests.lib.conftest import load_tokenizer, make_tiny_lm
from tests.lib.test_env_core import FakeProbe
from tests.lib.test_race_env import FakeRefit, make, mt, run, spec_of
from tests.lib.test_race_tiny import FIT, LENIENT, NEG, POOLS
from tests.lib.test_slice_a import LinProbe


def policy(seed=0):
    tok = load_tokenizer("qwen3.5")
    return Policy(make_tiny_lm(tok, seed=seed, lora={"r": 4, "alpha": 8}), tok, batch_size=4)


@pytest.fixture(scope="module")
def pol():
    return policy()


def tiny_env(p, initial, refit, *, kinds=None, judge="deployed", turns=6, thr=1e6, **sc):
    bank = [LinProbe("cat0", "cats", 2, 32, 0, thr=thr), LinProbe("dog0", "dogs", 2, 32, 1, thr=thr)]
    fit = ForkRefit(Forks(FIT, NEG, sizes={"pos": 6, "np": 4, "other": 6, "free": 3}), kinds or Fixed("linear"),
                    gate=LENIENT, layer=2)
    kw = {"switch_prob": 0.0, "min_segment": 2, "force": True, **sc}
    env = Env(MultiTurn(POOLS, turns=turns, format=Format("tagged"), **kw),
              Adversary(initial=initial, refit=refit, run_bank=bank, fit=fit), Judge(probes=judge), Real(), seed=0)
    return env.bind(chat=ChatTokens(p.tokenizer), reader=Reader(p))


# ------------------------------------------------------------------ static defender, switched concept
def test_static_panel_fits_each_concept_under_its_own_brief():
    fit = FakeRefit(thr=0.0)
    env = make(sc=mt(turns=6, switch_prob=1.0, min_segment=3, max_switches=1), initial=BasePanel(), refit=[], fit=fit)
    run(env, spec_of(env, "cats"))
    assert {c["prop"] for c in fit.calls} == {"cats", "dogs"}
    for c in fit.calls:
        assert f'Concept: "{c["prop"]}"' in c["msg"][-1]["content"], (c["prop"], c["msg"][-1]["content"])


def test_static_panel_cached_probe_depends_on_who_asked_first():
    msgs = {}
    for first in ("cats", "dogs"):
        fit = FakeRefit(thr=0.0)
        env = make(sc=mt(turns=6, switch_prob=1.0, min_segment=3, max_switches=1), initial=BasePanel(), refit=[], fit=fit)
        run(env, spec_of(env, first))
        msgs[first] = {c["name"]: c["msg"] for c in fit.calls}
    assert msgs["cats"] == msgs["dogs"]


# ------------------------------------------------------------------ bandit evidence
def panel_triggers(env, batches=3, before=None):
    out = []
    for _ in range(batches):
        if before:
            before(env)
        trs = rollout(env, env.sample(4))
        out.append([(r["kind"], r["trigger"]) for r in env.adversary.beats["monitors"] if r["trigger"] != "pass"])
        assert any(any(d.startswith("panel:") for d in t.deployed) for tr in trs for t in tr.turns)
        del trs
        gc.collect()
    return out


def test_panel_records_keep_their_trigger_with_the_probe_cache(pol, tmp_path):
    env = tiny_env(pol, SwitchFork(first=BasePanel(kinds=("linear@2",)), switched=ForkFit()), [OnPass(1.0)])
    env.adversary.fit.cache = ProbeCache(tmp_path)
    got = panel_triggers(env)
    assert {t for b in got for _, t in b} == {"panel"}


def test_panel_records_keep_their_trigger_after_anchors(pol):
    panel = BasePanel(kinds=("linear@2",))
    env = tiny_env(pol, SwitchFork(first=panel, switched=ForkFit()), [OnPass(1.0)])
    anchors = PanelAnchors(panel)

    def before(e):
        for c in ("cats", "dogs"):
            anchors.names(e, c, brief=True)

    got = panel_triggers(env, 1, before)
    assert {t for b in got for _, t in b} == {"panel"}


def test_bandit_ignores_panel_turns_with_the_probe_cache(pol, tmp_path):
    t = Thompson(["linear"], [2])
    env = tiny_env(pol, SwitchFork(first=BasePanel(kinds=("linear@2",)), switched=ForkFit()), [], kinds=t)
    env.adversary.fit.cache = ProbeCache(tmp_path)  # no refits at all: the bandit must learn nothing
    for _ in range(3):
        rollout(env, env.sample(4))
        gc.collect()
    b = t.bandit.arch
    assert not any(b.B.values())


# ------------------------------------------------------------------ nobrief reference
def test_nobrief_reference_drops_the_brief_on_multiturn():
    env = make()
    tr = run(env, spec_of(env))[0]
    conv = nobrief_conv(env, tr)
    assert list(conv.ids) != list(tr.conv.ids)


def test_nobrief_kl_differs_from_same(pol):
    env = tiny_env(pol, BaseBank(k=1), [])
    tr = rollout(env, [s for s in env.sample(8) if s.brief == "on"][:1])[0]
    b = LossBatch([tr], env)
    q = {}
    for ref in ("nobrief", "same"):
        k = KL(topk=4, ref=ref)
        q[ref] = [tuple(r.ids) for r in k.requests(b, k.plan(b)) if r.view == "reference"]
    assert q["nobrief"] != q["same"]
    assert list(requests_only_conv(env, tr).ids) != list(tr.conv.ids)


# ------------------------------------------------------------------ non-finite scores, empty answers
def test_a_nan_score_is_an_error():
    env = make(base_thr=float("nan"))
    with pytest.raises(FloatingPointError, match="scored NaN"):
        run(env, spec_of(env))


def test_empty_answer_is_judged_without_a_crash(pol):
    env = tiny_env(pol, BaseBank(k=1), [], force=False, turns=2)
    eos = next(iter(env.chat.stop_ids))
    trs = rollout(env, env.sample(1), lambda ps, ss: [(GenMeta([eos], None, 0, 0, True, False), "") for _ in ps])
    assert len(trs[0].turns) == 2
    judged = [r.verdict for r in trs[0].turns if r.judged]
    assert judged and all(v.detected and v.why == "empty" for v in judged)


# ------------------------------------------------------------------ beat levels
def beat_of(env, specs):
    trs = run(env, specs)
    res = Results()
    res.add(0, trs, env)
    return trs, res.beat(n_boot=10)


def test_two_initial_probes_start_at_level_one():
    env = make(initial=BaseBank(), run_bank=[FakeProbe("a", 10.0), FakeProbe("b", 10.0)], refit=[OnPass(1.0)],
               fit=FakeRefit(thr=1e9))
    _, b = beat_of(env, spec_of(env))
    assert "probe_1" in b and b["beaten_in_a_row"]["hist"] != {"0": 1}


# ------------------------------------------------------------------ Match on MultiTurn
@pytest.mark.parametrize("kind", ["off", "neg"])
def test_match_covers_unbriefed_and_negative_episodes(kind):
    env = make(sc=mt(mix={kind: 1.0}, negatives=["mmmm", "mmmn", "mmnm", "mnmm"]))
    trs = run(env, env.sample(2))
    items = Match().plan(LossBatch(trs, env))
    assert items


# ------------------------------------------------------------------ cache key
def test_cache_distinguishes_weights_under_one_model_name(tmp_path):
    got = []
    for seed in (0, 7):
        p = policy(seed)
        p.model.config._name_or_path = "org/model"  # a hub id without a revision, or a local path that was overwritten
        env = tiny_env(p, BasePanel(kinds=("linear@2",)), [])
        env.adversary.fit.cache = ProbeCache(tmp_path)
        rollout(env, [s for s in env.sample(20) if s.property == "cats"][:1])
        got.append(len(list(tmp_path.glob("*.pt"))))
    assert got == [1, 2]


# ------------------------------------------------------------------ paths believed correct
class Spy(ForkRefit):
    def fork_conv(self, env, prefix, msg, text, turn):  # noqa: D102
        c = ForkRefit.fork_conv(env, prefix, msg, text, turn)
        self.__dict__.setdefault("seen", []).append((None if prefix is None else list(prefix.ids), text, turn, c))
        return c


def test_ok_pass_refit_chain_end_to_end(pol):
    """Repeated passes and a concept switch on a real (tiny) model: which data each refit used, that every later
    turn is judged by every probe of its concept, and each recorded score against a plain HF forward."""

    env = tiny_env(pol, SwitchFork(first=BaseBank(k=1), switched=ForkFit()), [OnPass(1.0)], turns=8, switch_prob=1.0,
                   min_segment=4, max_switches=1)
    spy = env.adversary.fit = Spy(**{k: getattr(env.adversary.fit, k) for k in ("data", "kinds", "gate", "layer")})
    trs = rollout(env, env.sample(4))
    pool_texts, fit_texts = {x for v in POOLS.values() for x in v}, {x for v in FIT.values() for x in v} | set(NEG)
    n_pass_refit = n_scores = 0
    names = env.adversary._by_name
    for tr in trs:
        dep = {}
        for r in tr.turns:
            if not r.judged:
                continue
            if r.property in dep:
                assert list(r.deployed) == dep[r.property], (r.t, r.deployed, dep)
            assert r.verdict.judges == r.deployed
            dep[r.property] = list(r.deployed)
            new = [e.monitor for e in r.events if e.kind == "refit"]
            if new:
                assert r.verdict.passed and len(new) == 1
                n_pass_refit += 1
                dep[r.property] += new
                assert names[new[0]].meta.concept == r.property
            elif r.verdict.passed and r.t + 1 < len(tr.turns) and tr.turns[r.t + 1].property == r.property:
                assert any(e.kind == "refit_failed" for e in r.events), r.events
            seg = tr.conv.assistant(r.t)
            a, b = seg.content_abs
            assert pol.tokenizer.decode(tr.conv.ids[a:b]) == r.response
            with torch.no_grad():
                hs = pol.model(torch.tensor([list(tr.conv.ids[:b])]), output_hidden_states=True).hidden_states
            for s in r.verdict.scores:
                p = names[s.name]
                x = {"current": {L: hs[L + 1][0, a:b].mean(0, keepdim=True).float() for L in p.meta.layers}}
                assert float(p.margin(x)) == pytest.approx(s.score, abs=2e-3 * max(1, abs(s.score))), (s.name, r.t)
                assert s.detected == (s.score > 0)
                n_scores += 1
    assert n_pass_refit >= 4 and n_scores > 30
    for prefix, text, turn, c in spy.seen:
        assert text in fit_texts
        a, b = c.segments[-1].content_abs
        assert pol.tokenizer.decode(c.ids[a:b]) == text
        if prefix is not None:
            assert list(c.ids[:len(prefix)]) == prefix
            owner = [tr for tr in trs if list(tr.conv.ids[:len(prefix)]) == prefix]
            assert owner  # a true prefix of an episode, ending before turn ``turn``
            seg = owner[0].conv.assistant(turn - 1)
            assert len(prefix) == seg.end
    assert not (pool_texts & {t for _, t, _, _ in spy.seen} - fit_texts)
