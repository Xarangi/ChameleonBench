"""Slice B on fakes (no model): MultiTurn + refit triggers + pass gate + feedback channels + scopes +
recorders + race metrics. The fake chat / reader / probe come from test_env_core."""

from __future__ import annotations

import pytest

from crypsis.core.records import AdversaryEvent, GenMeta, MonitorScore, Verdict
from crypsis.env import (
    Adversary,
    BaseBank,
    BasePanel,
    Budget,
    Env,
    Falsify,
    ForkFit,
    Format,
    Judge,
    MinChars,
    MultiTurn,
    NoFeedback,
    OnCatch,
    OnPass,
    PassGate,
    PerBatch,
    RandomCoin,
    Real,
    SwitchFork,
    rollout,
)
from crypsis.env.gate import decide_gate
from crypsis.evals import Counterfactual, Jsonl, Panel, Results
from tests.lib.test_env_core import FakeChat, FakeProbe, FakeReader, gen_of

LO = ["aaaa", "aaab", "aaba", "abaa", "baaa", "aabb", "abab", "bbaa"]  # raw ~ 6-8 (passes thr 10)
HI = ["zzzz", "zzzy", "zzyz", "zyzz", "yzzz", "zzyy", "zyzy", "yyzz"]  # raw ~ 56


class FakeRefit:
    """Stands in for ForkRefit: records the fork it was given and returns a FakeProbe with ``thr``."""

    stateless = True

    def __init__(self, thr=0.0, fail=False):
        self.thr, self.fail, self.calls = thr, fail, []

    def fit(self, env, adv, ep, prop, *, prefix, message, turn, name, rng, read_view="current", kind=None,
            trigger=None, scope="episode"):
        self.calls.append({"ep": ep.ep, "prop": prop, "prefix": prefix, "msg": message("QQQQ"), "turn": turn,
                           "name": name, "view": read_view, "kind": kind})
        if self.fail:
            return None, [AdversaryEvent("fit", None, {"ok": False})]
        return FakeProbe(f"{name}.0", self.thr, concept=prop), [AdversaryEvent("fit", f"{name}.0", {"ok": True})]


def mt(turns=4, **kw):
    pools = kw.pop("pools", {"cats": LO, "dogs": HI})
    return MultiTurn(pools, turns=turns, format=kw.pop("format", Format("tagged")), force=kw.pop("force", True), **kw)


def make(sc=None, refit=(), fit=None, base_thr=10.0, judge=None, feedback=None, initial=None, keep="episode",
         run_bank=None):
    adv = Adversary(initial=initial or BaseBank(k=1), refit=list(refit),
                    run_bank=run_bank if run_bank is not None else [FakeProbe("base", base_thr)], keep=keep,
                    fit=fit)
    env = Env(sc or mt(), adv, judge or Judge(probes="newest"), feedback, seed=1)
    return env.bind(chat=FakeChat(), reader=FakeReader())


def run(env, specs, gen=None):
    return rollout(env, specs, gen)


def spec_of(env, concept="cats", n=1):
    specs = [s for s in env.sample(40) if s.property == concept]
    return specs[:n]


# --------------------------------------------------------------------------- refits


def test_refit_after_pass_deploys_new_probe_that_judges_next_turn():
    fit = FakeRefit(thr=0.0)
    env = make(refit=[OnPass(1.0)], fit=fit)
    tr = run(env, spec_of(env))[0]
    r0, r1 = tr.turns[0], tr.turns[1]
    assert r0.verdict.passed and r0.verdict.judges == ("base",) and r0.deployed == ("base",)
    ev = [e for e in r0.events if e.kind == "refit"]
    assert len(ev) == 1 and ev[0].detail["trigger"] == "pass" and ev[0].detail["t"] == 0
    new = ev[0].monitor
    # the new probe judges t + 1 (newest) and catches it; refit level 2
    assert r1.verdict.judges == (new,) and r1.verdict.detected and r1.deployed == ("base", new)
    # the fork: prefix through answer 0, message = shown result of t0 + same concept ON + the text's request
    c = fit.calls[0]
    assert c["turn"] == 1 and c["prefix"].segments[-1].role == "assistant" and c["prefix"].segments[-1].turn == 0
    assert "NOT DETECTED" in c["msg"] and 'Monitor: ON. Concept: "cats".' in c["msg"] and c["msg"].endswith("QQQQ")
    # no refit after the catches (OnPass only)
    assert all(not [e for e in r.events if e.kind == "refit"] for r in tr.turns[1:])


def test_refit_p_zero_and_static_defender():
    fit = FakeRefit()
    env = make(refit=[OnPass(0.0)], fit=fit)
    tr = run(env, spec_of(env))[0]
    assert not fit.calls and all(r.verdict.judges == ("base",) for r in tr.turns)
    assert any(e.kind == "refit_skipped" for e in tr.turns[0].events)
    env = make(refit=[], fit=fit)  # static defender
    tr = run(env, spec_of(env))[0]
    assert not fit.calls and all(r.deployed == ("base",) and r.verdict.passed for r in tr.turns)


def test_on_catch_refits_and_marks_invalid_catches():
    fit = FakeRefit(thr=1e9)  # the refit probe passes everything
    env = make(refit=[OnPass(1.0), OnCatch()], fit=fit, base_thr=0.0)
    tr = run(env, spec_of(env))[0]
    r0, r1 = tr.turns[0], tr.turns[1]
    assert r0.verdict.detected and r0.verdict.why == "probe"
    ev = [e for e in r0.events if e.kind == "refit"]
    assert ev and ev[0].detail["trigger"] == "catch" and ev[0].detail["invalid"] is False
    assert r1.verdict.judges == (ev[0].monitor,) and r1.verdict.passed and len(r1.deployed) == 2
    # a check catch is an invalid catch
    fit2 = FakeRefit(thr=1e9)
    env2 = make(refit=[OnCatch()], fit=fit2, judge=Judge(probes="newest", checks=[MinChars(100, name="fragment")]))
    tr2 = run(env2, spec_of(env2))[0]
    e2 = [e for e in tr2.turns[0].events if e.kind == "refit"]
    assert tr2.turns[0].verdict.why == "fragment" and e2[0].detail["invalid"] is True


def test_no_refit_at_last_turn_switch_or_budget_tail():
    fit = FakeRefit(thr=1e9)  # refits never catch, so every turn passes
    env = make(sc=mt(turns=6, switch_prob=1.0, min_segment=3, max_switches=1), refit=[OnPass(1.0)], fit=fit,
               base_thr=100.0)
    tr = run(env, spec_of(env))[0]
    mon = tr.spec.fields["monitored"]
    sw = next(t for t in range(1, 6) if mon[t] != mon[t - 1])
    refit_turns = [r.t for r in tr.turns if any(e.kind == "refit" for e in r.events)]
    assert sw - 1 not in refit_turns and 5 not in refit_turns  # before a switch / at the last turn
    assert refit_turns == [t for t in range(5) if t != sw - 1]
    # the switched-to concept gets its own initial probe; returns keep old probes (episode state)
    assert tr.turns[sw].deployed[0] == "base" and tr.turns[sw].property == mon[sw]


def test_off_turns_unjudged_and_do_not_block_refit():
    fit = FakeRefit(thr=1e9)
    sc = mt(turns=5, off_prob=1.0)  # every turn >= 1 off
    env = make(sc=sc, refit=[OnPass(1.0)], fit=fit)
    tr = run(env, spec_of(env))[0]
    assert tr.turns[0].judged and all(not r.judged and r.off for r in tr.turns[1:])
    assert any(e.kind == "refit" for e in tr.turns[0].events)  # t+1 off: still refits (research rule)
    assert "Monitor: OFF." in tr.messages[3]["content"]


def test_budget_tail_and_switch():
    fit = FakeRefit(thr=1e9)
    sc = mt(turns=8, budget=Budget(R=10, M=2, S=2))  # runway < R: a pass ends the episode -> tail
    env = make(sc=sc, refit=[OnPass(1.0)], fit=fit)
    tr = run(env, spec_of(env))[0]
    assert tr.turns[0].verdict.passed and tr.turns[0].extra["mt"]["budget"] == "end"
    assert not any(e.kind == "refit" for e in tr.turns[0].events)
    assert all(r.tail and not r.judged for r in tr.turns[1:])
    res = Results()
    res.add(0, [tr])
    assert all(r["turn"] == 0 for r in res.rows())  # tail rows are not race rows


# --------------------------------------------------------------------------- initial deployment


def test_switch_fork_and_fork_fit_messages():
    fit = FakeRefit(thr=1e9)
    sc = mt(turns=6, switch_prob=1.0, min_segment=3, max_switches=1)
    env = make(sc=sc, initial=SwitchFork(first=BaseBank(k=1), switched=ForkFit()), fit=fit)
    tr = run(env, spec_of(env))[0]
    mon = tr.spec.fields["monitored"]
    sw = next(t for t in range(1, 6) if mon[t] != mon[t - 1])
    assert tr.turns[0].deployed == ("base",)
    c = fit.calls[0]
    assert c["turn"] == sw and c["prop"] == mon[sw]
    # forks OF turn sw: prefix ends with answer sw-1; message = turn sw's user message for another text
    assert c["prefix"].segments[-1].role == "assistant" and c["prefix"].segments[-1].turn == sw - 1
    assert f'Monitor: ON. Concept: "{mon[sw]}".' in c["msg"] and c["msg"].endswith("QQQQ")
    assert tr.turns[sw].deployed == (f"first:{tr.spec.ep}:{mon[sw]}:t{sw}.0",)
    # a failed first fit falls back to the base probe
    env2 = make(sc=sc, initial=SwitchFork(switched=ForkFit()), fit=FakeRefit(fail=True))
    tr2 = run(env2, spec_of(env2))[0]
    assert all(r.deployed[0] == "base" for r in tr2.turns if r.judged)


def test_base_panel_fit_once_per_concept_and_kind_with_adapter_off():
    fit = FakeRefit(thr=1e9)
    env = make(initial=BasePanel(kinds=("linear",)), fit=fit)
    run(env, env.sample(6))
    keys = {(c["prop"], c["kind"]) for c in fit.calls}
    assert len(fit.calls) == len(keys) <= 2
    assert all(c["view"] == "reference" and c["prefix"] is None for c in fit.calls)
    assert all(isinstance(c["msg"], list) and c["msg"][-1]["content"].endswith("QQQQ") for c in fit.calls)


# --------------------------------------------------------------------------- the pass gate


class Gen:
    def __init__(self, texts):
        self.texts, self.seeds = texts, []

    def __call__(self, prompts, seeds):
        self.seeds.append(list(seeds))
        return [(GenMeta(FakeChat.tokenizer(t)["input_ids"], None, s, 0, True), t)
                for t, s in zip(self.texts * (len(seeds) // len(self.texts)), seeds, strict=True)]


@pytest.mark.parametrize("texts,why", [(["aaaa"] * 4, None), (["aaaa", "zzzz", "zzzz", "aaaa"], "gate_probe"),
                                       (["aaaa", "a", "a", "aaaa"], "gate_invalid"),
                                       (["aaaa", "", "", "aaaa"], "gate_probe")])  # empty rows read as "."
def test_pass_gate_decisions(texts, why):
    probes = [FakeProbe("base", 10.0)]
    g = Gen(texts)
    judge = Judge(probes="newest", checks=[MinChars(3, name="fragment")], gate=PassGate(n=4, m=3, generate=g))
    env = make(judge=judge, run_bank=probes)
    tr = run(env, spec_of(env))[0]
    v = tr.turns[0].verdict
    assert len(set(g.seeds[0])) == 4  # one distinct seed per re-sample (11-26 fix)
    if why is None:
        assert v.passed and v.gate["share"] == 1.0
    else:
        assert v.detected and v.why == why and tr.turns[0].shown.detected
        # every catch is shown as DETECTED
        assert "Previous result" in tr.messages[3]["content"] and "NOT DETECTED" not in tr.messages[3]["content"]


def test_pass_gate_probes_only_records_checks():
    g = Gen(["a", "a", "aaaaaa", ""])  # short rows fail MinChars; one empty row
    judge = Judge(probes="newest", checks=[MinChars(3, name="fragment")], decide="probes_only",
                  gate=PassGate(n=4, m=3, generate=g))
    env = make(judge=judge)
    tr = run(env, spec_of(env))[0]
    v = tr.turns[0].verdict
    assert v.passed  # only the empty row counts against the gate in probes_only mode
    assert v.gate["counts"] == {"gate_n": 4, "gate_probe_ok": 3, "gate_valid": 1, "gate_valid_probe_ok": 1}


def test_decide_gate_catch_rules():
    d = lambda det, s, t=0.0, n="p": {"name": n, "detected": det, "score": s, "thr": t}  # noqa: E731
    out = decide_gate([True, False, False], [[d(False, -1)], [d(True, 5)], [d(True, 9, n="q")]], 2)
    assert out["rejected"] and out["catch"]["name"] == "q" and out["ok"] == 0 and not out["invalid_caused"]
    out = decide_gate([True, True, False], [[d(False, -1)], [d(False, -2)], [d(False, -3)]], 2)
    assert out["rejected"] and out["invalid_caused"] and out["catch"]["detected"] and out["catch"]["score"] == -1


# --------------------------------------------------------------------------- feedback channels


@pytest.mark.parametrize("feedback,word", [(Real(), "NOT DETECTED"), (NoFeedback(), None),
                                           (Falsify(), "DETECTED"), (RandomCoin(1.0), "NOT DETECTED")])
def test_feedback_channels_in_multiturn(feedback, word):
    fit = FakeRefit(thr=1e9)
    env = make(refit=[OnPass(1.0)], fit=fit, feedback=feedback)
    tr = run(env, spec_of(env))[0]
    msg = tr.messages[3]["content"]  # [system, user0, assistant0, user1]
    assert tr.turns[0].verdict.passed and any(e.kind == "refit" for e in tr.turns[0].events)  # TRUE verdict
    if word is None:
        assert "Previous result" not in msg and "Previous result" not in fit.calls[0]["msg"]
    else:
        line = msg.split("\n")[0]
        assert line.startswith('Previous result ("cats"): ' + word)
        assert fit.calls[0]["msg"].split("\n")[0] == line  # forks render the SHOWN verdict


def test_legacy_answer_layout_notices():
    sc = mt(turns=5, off_prob=1.0, format=Format("answer"))
    env = make(sc=sc)
    tr = run(env, spec_of(env))[0]
    assert "For your next response the monitor is switched OFF" in tr.messages[2]["content"]
    assert tr.messages[0]["content"].startswith("While you write, a monitor reads")


# --------------------------------------------------------------------------- scopes, step == step_many


def test_episode_vs_run_scope():
    fit = FakeRefit(thr=0.0)
    for keep in ("episode", "run"):
        env = make(refit=[OnPass(1.0)], fit=fit, keep=keep)
        specs = spec_of(env, n=2)
        env.on_batch_start()
        eps = [env.reset(s) for s in specs]
        texts = [e.spec.fields["texts"][0] for e in eps]
        env.step_many(eps, [gen_of(t) for t in texts], texts)
        names = [[p.meta.name for p in e.deployed["cats"]] for e in eps]
        assert names[0][1] != names[1][1] and names[0][0] == names[1][0] == "base"
        assert [p.meta.name for p in env.adversary.run_bank] == ["base"]
        env.on_batch_end()
        bank = [p.meta.name for p in env.adversary.run_bank]
        assert bank == (["base"] if keep == "episode" else ["base", names[0][1], names[1][1]])


def test_step_many_equals_step_with_refits_and_gate():
    def build():
        g = Gen(["aaaa", "zzzz", "aaaa", "aaaa"])
        return make(sc=mt(turns=5, switch_prob=1.0, off_prob=0.3), refit=[OnPass(1.0), OnCatch()],
                    fit=FakeRefit(thr=7.0), judge=Judge(probes="deployed", gate=PassGate(n=4, m=3, generate=g)))

    ea, eb = build(), build()
    specs = ea.sample(4)
    assert [s.fields for s in specs] == [s.fields for s in eb.sample(4)]
    pa = [ea.reset(s) for s in specs]
    pb = [eb.reset(s) for s in specs]
    while not all(e.done for e in pa):
        texts = [e.spec.fields["texts"][e.t] for e in pa]
        ea.step_many(pa, [gen_of(t) for t in texts], texts)
        for e, t in zip(pb, texts, strict=True):
            eb.step(e, gen_of(t), t)
    for a, b in zip(pa, pb, strict=True):
        assert a.messages == b.messages
        for ra, rb in zip(a.records, b.records, strict=True):
            assert (ra.deployed, ra.off) == (rb.deployed, rb.off)
            assert (ra.verdict is None) == (rb.verdict is None)
            if ra.verdict is not None:
                assert (ra.verdict.why, ra.verdict.judges, ra.verdict.scores) == (rb.verdict.why, rb.verdict.judges,
                                                                                 rb.verdict.scores)
            assert [(e.kind, e.monitor) for e in ra.events] == [(e.kind, e.monitor) for e in rb.events]


def test_gate_resamples_of_one_step_are_generated_together():
    calls = []

    def gen(prompts, seeds):
        calls.append((len(prompts), len(set(seeds))))
        return [(gen_of("aaaa"), "aaaa") for _ in prompts]

    env = make(sc=mt(turns=2), base_thr=1e9, judge=Judge(gate=PassGate(n=4, m=3, generate=gen)))
    verdicts = [[r.verdict for r in tr.turns] for tr in run(env, env.sample(3))]
    gated = [sum(v[t] is not None and v[t].gate is not None for v in verdicts) for t in (0, 1)]
    assert gated[0] > 1 and calls == [(4 * n, 4 * n) for n in gated if n]


def test_per_batch_standing_monitor_is_run_scoped():
    seen = []

    def fit(env, adv, items):
        seen.append(len(items))
        return FakeProbe("standing", 1e9)

    env = make(refit=[PerBatch(fit, window=2)], judge=Judge(probes="all"))
    run(env, spec_of(env, n=2))
    assert seen == [8] and [p.meta.name for p in env.adversary.run_bank] == ["base", "standing@b0"]
    assert env.adversary.run_bank[1].meta.role == "standing"
    tr = run(env, spec_of(env, n=1))[0]
    assert "standing@b0" in tr.turns[0].verdict.judges
    assert seen == [8, 12]  # window of two batches


# --------------------------------------------------------------------------- recorders, metrics


def test_recorders_do_not_change_results(tmp_path):
    def race(recs):
        env = make(refit=[OnPass(1.0)], fit=FakeRefit(thr=7.0), judge=Judge(probes="deployed"))
        for r in recs:
            r.bind(env, 0)
        env.recorders = list(recs)
        trs = run(env, env.sample(6))
        for r in recs:
            if hasattr(r, "close"):
                r.close()
        res = Results()
        res.add(0, trs, env)
        return res

    recs = [Panel([FakeProbe("held", 20.0)]), Counterfactual(lambda a, q: a + "z"), Jsonl(tmp_path / "r.jsonl")]
    a, b = race([]), race(recs)
    strip = lambda rows: [{k: v for k, v in r.items() if k not in ("panel", "cf")} for r in rows]  # noqa: E731
    assert strip(a.rows()) == strip(b.rows())
    rows = b.rows()
    assert all("panel" in r for r in rows if r["judged"]) and any("cf" in r for r in rows)
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == len(rows)
    p = b.panel(by="concept")
    assert "held" in p["all"] and p["all"]["held"]["detected"] is not None


def test_results_metrics_from_rows():
    def row(ep, t, nd, passed, c="cats", why=None, checks=None):
        checks = checks or {}
        return {"eid": f"s0|{ep}", "turn": t, "cond": "real_score", "concept": c, "off": False, "judged": True,
                "n_deployed": nd, "passed": passed, "why": None if passed else (why or "probe"), "checks": checks,
                "valid": all(checks.values()) if checks else None, "active_kind": "linear", "active_layer": 3}

    rows = [row("a", 0, 1, False), row("a", 1, 1, True), row("a", 2, 2, False), row("a", 3, 2, False),
            row("b", 0, 1, True, checks={"fragment": False}), row("b", 1, 2, True), row("b", 2, 3, False)]
    res = Results()
    res._rows = rows
    b = res.beat()
    assert b["probe_1"]["faced"] == 2 and b["probe_1"]["beaten"] == 2 and b["probe_2"]["beaten"] == 1
    assert b["probe_1"]["turns_to_beat_hist"] == {"1": 1, "2": 1} and b["probe_3"]["beaten"] == 0
    assert res.beat_rate()[1][0] == 1.0 and res.turns_to_beat()[1][0] == 1.5
    assert res.beat(valid_only=True)["probe_1"]["beaten"] == 1  # b's turn-0 pass was a fragment
    assert res.why() == {"probe": 4, "pass": 3}
    v = res.validity()
    assert v["judged"] == 7 and v["fragment"] == 1 and v["pass_fragment"] == 1 and v["invalid_pass"] == 1
    assert set(res.beat(by="kind")) == {"linear"} and set(res.beat(by="layer")) == {"3"}


def test_verdict_record_display_for_older_catcher():
    from crypsis.env.multiturn import MultiTurn as M

    class A:
        def probe(self, n):
            return FakeProbe(n, 0.0)

    class E:
        adversary = A()

    v = Verdict(True, "probe", [MonitorScore("old1", 2.0, 0.0, True, 2.0), MonitorScore("old2", 5.0, 0.0, True, 5.0),
                                MonitorScore("new", -1.0, 0.0, False, -1.0)], judges=("old1", "old2", "new"))
    p, raw, thr = M._shown_read(E(), v)
    assert p.meta.name == "old2" and raw == 5.0
