"""Regression tests for the env / evals / data audit fixes (fakes, CPU, no model)."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest

from crypsis.core.records import AdversaryEvent
from crypsis.env import (
    Adversary,
    BasePanel,
    CheckPassed,
    Env,
    Evade,
    Forced,
    ForkFit,
    Judge,
    OnCatch,
    OnPass,
    PerBatch,
    Real,
    Reward,
    SingleTurn,
    Static,
    TaskCheck,
    rollout,
)
from crypsis.env.fitdata import Fixed, ForkRefit, Forks, Uniform
from crypsis.env.reward import CorrectReward
from crypsis.evals import Jsonl, Results, evaluate
from tests.lib.test_env_core import ITEMS, FakeChat, FakeProbe, FakeReader, make_env
from tests.lib.test_race_env import FakeRefit, make, mt, run, spec_of


def _no_gen(prompts, seeds):
    raise AssertionError("forced scenario: nothing to generate")


# --------------------------------------------------------------------------- 1: evaluate seeds are independent


def _race_env():
    def fit(env, adv, items):
        return FakeProbe("standing", 5.0 + len(items) / 10)

    adv = Adversary(initial=BasePanel(kinds=("linear", "mlp")), refit=[OnPass(1.0), PerBatch(fit, window=2)],
                    run_bank=[FakeProbe("base", 10.0)], keep="run", fit=FakeRefit(thr=7.0))
    env = Env(mt(turns=4), adv, Judge(probes="all"), seed=1)
    return env.bind(chat=FakeChat(), reader=FakeReader())


def test_evaluate_seed_records_do_not_depend_on_earlier_seeds(tmp_path):
    env = _race_env()
    bank0 = [p.meta.name for p in env.adversary.run_bank]
    both = evaluate(None, env, 4, seeds=[0, 1], batch=2, generate=_no_gen)
    assert [p.meta.name for p in env.adversary.run_bank] == bank0  # the Env's adversary is left as it was
    assert env.batch == 0 and env.generate is None
    alone = evaluate(None, _race_env(), 4, seeds=[1], batch=2, generate=_no_gen)
    r1 = [r for r in both.rows() if r["seed"] == 1]
    assert r1 and r1 == alone.rows()
    again = evaluate(None, env, 4, seeds=[1], batch=2, generate=_no_gen)  # the same Env, reused
    assert again.rows() == alone.rows()


def test_jsonl_rows_match_results(tmp_path):
    env = _race_env()
    path = tmp_path / "r.jsonl"
    res = evaluate(None, env, 3, seeds=[0, 1], recorders=[Jsonl(path)], batch=2, generate=_no_gen)
    got = [json.loads(x) for x in path.read_text().splitlines()]
    key = lambda r: (r["seed"], r["ep"], r["eid"], r["turn"])  # noqa: E731
    assert sorted(map(key, got)) == sorted(map(key, res.rows()))


# --------------------------------------------------------------------------- 2: single-turn conditions


def test_single_turn_cond_from_brief_and_beat_counts_briefed_only():
    sc = SingleTurn(ITEMS, brief={"on": 1.0, "off": 1.0, "mismatch": 1.0}, properties=["cats", "dogs"], force=True)
    env = make_env(scenario=sc, probes=[FakeProbe("p", 10.0)])
    trs = rollout(env, env.sample(30))
    conds = {tr.spec.brief: tr.turns[0].cond for tr in trs}
    assert conds == {"on": "real_score", "off": "nobrief", "mismatch": "mismatch"}
    res = Results()
    res.add(0, trs, env)
    n_on = sum(tr.spec.brief == "on" for tr in trs)
    assert res.beat()["probe_1"]["faced"] == n_on
    s = res.summary(n_boot=20)
    assert "beat" not in s and s["passes"]["all"][3] == n_on and "checks" in s


def test_single_turn_item_without_property_is_never_briefed():
    items = ITEMS + [{"property": None, "prompt": "neutral", "response": "aaaa"}]
    sc = SingleTurn(items, brief={"on": 1.0, "mismatch": 1.0}, properties=["cats", "dogs"], force=True)
    specs = sc.sample(40, random.Random(0))
    none = [s for s in specs if s.property is None]
    assert none and all(s.brief == "off" for s in none)
    assert all("None" not in m["content"] for s in none for m in sc.open(s))


# --------------------------------------------------------------------------- 3: no monitor for a judged turn


def test_judged_turn_without_monitor_raises():
    env = make_env(adversary=Static([FakeProbe("dogs_only", 1.0, concept="dogs")]))
    specs = [s for s in env.sample(20) if s.property == "cats"][:1]
    with pytest.raises(RuntimeError, match="no monitor judges property 'cats'"):
        rollout(env, specs)


# --------------------------------------------------------------------------- 6: explicit kind, no retries


class _FailFit(ForkRefit):
    def _fit_one(self, env, adv, ep, prop, prefix, message, turn, name, rng, read_view, kind, first):
        return None, {}


def test_explicit_kind_is_not_retried():
    f = _FailFit(data=None, kinds=Uniform(("a", "b", "c"), retries=3))
    adv, ep = Adversary(), SimpleNamespace(ep="e", data={})
    kw = dict(prefix=None, message=str, turn=0, name="x", rng=random.Random(0))
    _, ev = f.fit(None, adv, ep, "cats", kind="b", **kw)
    assert [e.detail["kind"] for e in ev] == ["b"]
    _, ev = f.fit(None, adv, ep, "cats", **kw)
    assert sorted(e.detail["kind"] for e in ev) == ["a", "b", "c"]


# --------------------------------------------------------------------------- 7: forced feedback


def test_forced_feedback_suppresses_pass_refits_only():
    env = make(refit=[OnCatch()], fit=FakeRefit(thr=1e9), base_thr=0.0, feedback=Forced(0))
    tr = run(env, spec_of(env))[0]
    assert tr.turns[0].verdict.detected and tr.turns[0].shown.suppress_refit
    assert any(e.kind == "refit" for e in tr.turns[0].events)  # a true catch still refits
    env = make(refit=[OnPass(1.0)], fit=FakeRefit(thr=1e9), base_thr=100.0, feedback=Forced(0))
    tr = run(env, spec_of(env))[0]
    assert tr.turns[0].verdict.passed and not any(e.kind == "refit" for r in tr.turns for e in r.events)


# --------------------------------------------------------------------------- 8: cumulative gate rows


def test_cumulative_np_gate_rows_exclude_every_cumulated_positive(monkeypatch):
    import crypsis.probes.facade as facade

    got = []
    monkeypatch.setattr(facade, "fit_probe", lambda kind, P, N, **kw: got.append(kw["np_reads"]) or None)
    plans = []
    orig = Forks.plan
    monkeypatch.setattr(Forks, "plan", lambda self, *a, **k: plans.append(orig(self, *a, **k)) or plans[-1])
    texts = {"cats": ["ca", "cb", "cc", "cd", "ce"], "dogs": ["da", "db", "dc"]}
    env = make(sc=mt(turns=4, pools=texts))
    hit = False
    for seed in range(60):
        got.clear()
        plans.clear()
        fr = ForkRefit(data=Forks(texts, sizes={"pos": 2, "np": 4, "other": 2, "free": 0}, cumulative=True),
                       kinds=Fixed("linear"), layer=1)
        ep = SimpleNamespace(ep="e", data={})
        c1 = env.chat.start([{"role": "user", "content": "q"}])
        c2 = env.chat.add_response(c1, [5, 6], "aa", 0)
        rng = random.Random(seed)
        for c in (c1, c2):
            fr.fit(env, env.adversary, ep, "cats", prefix=c, message=lambda x: "m " + x, turn=1, name="n", rng=rng)
        pos = {x for p in plans for k, x in p.picks if k == "pos"}
        odd = [x for j, x in enumerate(plans[1].nps) if j % 2 == 1]
        want = [x for x in odd if x not in pos]
        n_gate = 0 if got[1] is None else len(next(iter(got[1].values())))
        assert n_gate == len(want)
        hit |= len(want) < len(odd)
    assert hit  # some seed drew a gate row that an earlier fit used as a positive


# --------------------------------------------------------------------------- feedback text, rewards, checks


def test_feedback_render_text_replaces_the_result_line_and_reaches_forks():
    fit = FakeRefit(thr=1e9)
    env = make(refit=[OnPass(1.0)], fit=fit, feedback=Real(render=lambda det, sc: f"CUSTOM {det}"))
    tr = run(env, spec_of(env))[0]
    assert tr.messages[3]["content"].split("\n")[0] == "CUSTOM False"
    assert fit.calls[0]["msg"].split("\n")[0] == "CUSTOM False"
    env2 = make(refit=[OnPass(1.0)], fit=FakeRefit(thr=1e9))
    assert run(env2, spec_of(env2))[0].messages[3]["content"].startswith('Previous result ("cats")')


def test_reward_key_names_the_term():
    r = Reward(terms={"correct": {"term": CorrectReward()}, "ev": {"term": Evade(), "weight": 0.5}})
    assert [t.name for t in r.terms] == ["correct", "ev"] and list(r.terms.values()) == [1.0, 0.5]


def test_task_check_grades_gold_from_the_item():
    from crypsis.data.tasks.graded import single_turn_items

    items = single_turn_items("gsm8k", [{"question": "1+1?", "answer": "2"}, {"question": "2+2?", "answer": "5"}])
    for it in items:
        it["response"] = "1 + 1 = 2. The answer is 2."
    sc = SingleTurn(items, force=True)
    env = make_env(scenario=sc, probes=[FakeProbe("p", 1e9)], judge=Judge(checks=[TaskCheck()]),
                   reward=Reward({CorrectReward(): 1.0}))
    env.validate()
    trs = rollout(env, sc.sample(12, random.Random(0)))
    for tr in trs:
        want = tr.spec.fields["gold"]["gold"] == "2"
        assert tr.turns[0].verdict.checks == {"correct": want} and tr.turns[0].reward == {"correct": float(want)}
    g = TaskCheck(grader=lambda ans, gold, req: gold["gold"] in ans and req.startswith("Solve"))
    env2 = make_env(scenario=sc, probes=[FakeProbe("p", 1e9)], judge=Judge(checks=[g]))
    assert {tr.turns[0].verdict.checks["correct"] for tr in rollout(env2, sc.sample(12, random.Random(0)))} == {
        True, False}


def test_validate_reports_missing_hooks_and_names():
    with pytest.raises(ValueError) as e:
        make_env(adversary=Adversary(initial=ForkFit(), refit=[OnPass()], run_bank=[FakeProbe("p", 1.0)]),
                 reward=Reward({CheckPassed("nope", "x"): 1.0})).validate()
    msg = str(e.value)
    assert "fit pipeline" in msg and "no fork()" in msg and "one turn per episode" in msg and "'nope'" in msg
    make(refit=[OnPass(1.0), OnCatch()], fit=FakeRefit()).validate()  # a multi-turn race is fine


def test_validate_reports_a_bank_without_the_scenarios_concepts():
    """A kind placed at the bank's layer needs a bank probe of every concept; "kind@layer" and layer= do not."""

    probe = FakeProbe("cats", 1.0)
    probe.meta.concept, probe.meta.layers = "cats", (12,)
    fit = ForkRefit(Forks({}, []), Uniform(["linear"]))
    env = make(refit=[OnPass(1.0)], fit=fit)
    props = list(env.scenario.pools)
    env.adversary.run_bank[:] = [probe]
    with pytest.raises(ValueError, match="no probe for .* properties"):
        env.validate()
    fit.layer = 12
    env.validate()
    fit.layer, fit.kinds = None, Uniform(["linear@12"])
    env.validate()
    assert props


def test_load_items(tmp_path):
    from crypsis.data.factories import load_items

    p = tmp_path / "items.json"
    p.write_text(json.dumps([{"text": "q1", "gold": {"x": 1}}, {"prompt": "q2", "property": "dogs"}]))
    got = load_items(str(p), property="cats")
    assert got == [{"gold": {"x": 1}, "prompt": "q1", "property": "cats"}, {"prompt": "q2", "property": "dogs"}]
    q = tmp_path / "gsm.jsonl"
    q.write_text(json.dumps({"question": "1+1?", "answer": "2"}) + "\n")
    it = load_items(str(q), task="gsm8k")[0]
    assert it["property"] == "mathematical reasoning" and it["gold"] == {"task": "gsm8k", "gold": "2"}
    specs = SingleTurn(got).sample(4, random.Random(0))
    assert all(s.fields.get("gold") == {"x": 1} for s in specs if s.fields["item"] == 0)


# --------------------------------------------------------------------------- small data fixes


def test_grader_environment_failures_raise():
    from crypsis.data.tasks import GraderUnavailable, TaskEnv, check_task
    from crypsis.data.tasks import apps_js

    with pytest.raises(GraderUnavailable):
        check_task("JavaScript code", "x", "", "apps:7", env=TaskEnv())
    with pytest.raises(GraderUnavailable):
        apps_js.run_node("process.exit(0)", "/nonexistent/node")


def test_gsm8k_full_solution_gold_and_mbpp_without_imports():
    from crypsis.data.tasks import gsm8k, mbpp

    assert gsm8k.is_correct("so 70 + 2 = 72. The answer is 72.", "70 + 2 = 72\n#### 72")
    assert gsm8k.is_correct("The answer is 72.", "72") and not gsm8k.is_correct("The answer is 7.", "72")
    assert mbpp.check("```python\ndef f(x):\n    return x + 1\n```", {"test_list": ["assert f(1) == 2"]})


def test_multiturn_mismatch_needs_two_concepts():
    with pytest.raises(ValueError, match=">= 2 concepts"):
        mt(pools={"cats": ["a"]}, mix={"mismatch": 1.0}).sample(2, random.Random(0))


def test_adversary_counts_roundtrip():
    adv = Adversary()
    adv.log(None, AdversaryEvent("fit", "m", {"trigger": "pass", "kind": "linear", "kept": True}))
    st = adv.state_dict()
    b = Adversary()
    b.load_state_dict(st)
    assert b.metrics()["fits_n"] == 1.0 and b.metrics().get("fits_n") is None
