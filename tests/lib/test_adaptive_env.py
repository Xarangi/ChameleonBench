"""The adaptive parts of the environment: kind and concept bandits (against the research code on a fixed outcome
sequence), kind mixtures, detector buffers, standing detectors, per-batch refits, component state, reward conditions,
item coverage, log fields, custom probe kinds and depth-relative layers. CPU, no model."""

from __future__ import annotations

import collections
import copy
import importlib.util
import random
import sys
import types
from pathlib import Path

import pytest
import torch

from crypsis.core.records import ReadResult
from crypsis.env import (
    Adversary,
    BaseBank,
    BatchFit,
    CheckPassed,
    ConceptThompson,
    DetectorBuffer,
    Evade,
    Fixed,
    ForkRefit,
    Forks,
    Judge,
    Mix,
    OnCatch,
    OnPass,
    Pass,
    PerBatch,
    Ramp,
    Real,
    Reward,
    SingleTurn,
    Standing,
    StandingDetector,
    Static,
    Thompson,
    Uniform,
    rollout,
)
from crypsis.env.curriculum import Bandit, Factored
from crypsis.env.detectors import fit_standing
from crypsis.evals import evaluate
from crypsis.probes.facade import MonitorProbe, ProbeBank, fit_probe
from crypsis.probes.fit import GateFail
from crypsis.probes.gates import GateConfig
from crypsis.probes.layers import resolve_kind, resolve_layer, resolve_tree
from tests.lib.test_env_core import FakeProbe, make_env
from tests.lib.test_race_env import HI, LO, FakeRefit, make, mt, run, spec_of

TICA = Path("/project/aip-rrabba/sneheel/crypsis/oracles/capfix-det-d87a60b/src/next_chameleons/tica")
TOY = "tests.lib.toy_kind.MEAN_GAP"
needs_oracle = pytest.mark.skipif(not TICA.is_dir(), reason="oracle checkout missing")


def oracle(name):
    spec = importlib.util.spec_from_file_location(f"oracle_{name}", TICA / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- the bandits against the research

ARCHS, MULTI, LAYERS = ["linear", "maxpool", "attnpool"], ["ens4_linear", "ens4_mlp"], [8, 12, 16]


def outcomes(seed, steps=40, n=12):
    r = random.Random(seed)
    kinds = [f"{a}@{x}" for a in ARCHS for x in LAYERS] + MULTI + ["evdetsel@12", "standing:evdetsel@16", "knnsel@14"]
    return [[{"kind": r.choice(kinds), "concept": r.choice("abcde"), "turns": r.randrange(0, 7),
              "beaten": r.random() < 0.4} for _ in range(n)] for _ in range(steps)]


@needs_oracle
def test_kind_bandit_equals_the_research_bandit():
    old = oracle("curriculum").FactoredThompson(ARCHS, MULTI, LAYERS, gamma=0.95, floor=0.2, cap=0.3, max_turns=50)
    new = Factored(ARCHS, MULTI, LAYERS, gamma=0.95, floor=0.2, cap=0.3, max_turns=50)
    ra, rb, drawn = random.Random(3), random.Random(3), set()
    for recs in outcomes(0):
        old.update(recs, key="kind")
        new.update(recs)
        for ex in ((), ("linear@8", "ens4_mlp")):
            a, b = old.sample(ra, exclude=ex), new.sample(rb, exclude=ex)
            assert a == b and b not in ex
            drawn.add(b)
    assert ra.getstate() == rb.getstate() and len(drawn) > 6


@needs_oracle
def test_concept_bandit_equals_the_research_bandit():
    kw = dict(gamma=0.95, floor=0.2, cap=0.3, max_turns=50, cap_rel=3.0)
    old, new = oracle("curriculum").DiscountedThompson(list("abcde"), **kw), Bandit(list("abcde"), **kw)
    ra, rb = random.Random(5), random.Random(5)
    for recs in outcomes(1):
        old.update(recs, key="concept")
        new.update(recs, lambda r: r["concept"])
        assert old.probs(ra) == new.probs(rb)


def test_ramp():
    r = Ramp(delay=50, steps=100, mix_max=0.7)
    assert [r(b) for b in (0, 49, 50, 100, 150, 900)] == pytest.approx([0, 0, 0, 0.35, 0.7, 0.7])
    assert Ramp(50, 100, 0.7, offset=1800)(0) == 0.7 and Ramp()(0) == 1.0


# --------------------------------------------------------------------------- kind choice


def rec(kind, turns, beaten, trigger="pass"):
    return {"ep": "e", "property": "cats", "kind": kind, "trigger": trigger, "turns": turns, "beaten": beaten}


def test_thompson_prefers_kinds_that_survive_and_ignores_the_panel():
    t = Thompson(["linear", "maxpool"], [8, 12], cap=1.0)  # with 2 arms the default cap would mean uniform
    for _ in range(40):
        t.observe(None, [rec("linear@8", 1, True)] * 5 + [rec("maxpool@12", 9, False)] * 5
                  + [rec("linear@12", 50, False, "panel")] * 50)
    n = collections.Counter(t.pick(random.Random(i)) for i in range(400))
    assert n["maxpool@12"] > 3 * n["linear@8"]
    assert t.bandit.arch.hazard()["linear"] > 0.8
    # a fixed "kind@layer" arm learns from its own records
    f = Thompson(["linear@3", "maxpool@4"])
    f.observe(None, [rec("linear@3", 1, True)] * 20)
    assert f.bandit.arch.B["linear@3"] == 20 and sorted(f.support()) == ["linear@3", "maxpool@4"]


def test_mix_probabilities_and_fallbacks():
    env = types.SimpleNamespace(batch=0, adversary=types.SimpleNamespace(standing={"evdetsel@16": object()}))
    det = Uniform(["evdetsel@12", "evdetsel@16"])
    m = Mix(0.5, Mix(0.3, Standing(["evdetsel@12", "evdetsel@16"]), det), Uniform(["linear@8"]))
    rng = random.Random(0)
    n = collections.Counter(m.pick(rng, env=env) for _ in range(20000))
    assert n["linear@8"] / 20000 == pytest.approx(0.5, abs=0.02)
    assert n["standing:evdetsel@16"] / 20000 == pytest.approx(0.15, abs=0.02) and "standing:evdetsel@12" not in n
    env.adversary.standing = {}
    assert all(not m.pick(rng, env=env).startswith("standing") for _ in range(200))
    assert {m.pick(rng, exclude=det.kinds, env=env) for _ in range(50)} == {"linear@8"}


# --------------------------------------------------------------------------- turns-to-beat records


class FitProbe(FakeRefit):
    def fit(self, env, adv, ep, prop, **kw):
        p, ev = super().fit(env, adv, ep, prop, **kw)
        p.meta.context.update({"fit": kw["name"], "kind": "linear@8", "trigger": kw["trigger"]})
        return p, ev


def test_beat_records_turns_and_censoring():
    env = make(sc=mt(turns=5), refit=[OnPass(1.0)], fit=FitProbe(thr=0.0))  # base passes, the refit catches all
    run(env, spec_of(env))
    b = env.adversary.beats
    assert [(r["kind"], r["turns"], r["beaten"], r["trigger"]) for r in b["monitors"]] == [("linear@8", 4, False, "pass")]
    assert [(r["turns"], r["beaten"]) for r in b["segments"]] == [(1, True)]


def test_a_catch_refit_joins_the_open_record():
    env = make(sc=mt(turns=5), refit=[OnPass(1.0), OnCatch()], fit=FitProbe(thr=0.0))
    run(env, spec_of(env))
    assert [(r["turns"], r["beaten"]) for r in env.adversary.beats["monitors"]] == [(4, False)]


def test_concept_curriculum_moves_to_the_harder_concept_and_resumes():
    def env_():
        sc = mt(turns=2, concept_weights=ConceptThompson(cap=1.0))  # LO texts always pass, HI texts never do
        return make(sc=sc)

    env = env_()
    assert env.scenario.weights() is None
    for _ in range(15):
        run(env, env.sample(8))
    w = env.scenario.weights()
    assert w["dogs"] > 0.7 and sum(w.values()) == pytest.approx(1)
    st = copy.deepcopy(env.state_dict())
    other = env_()
    other.load_state_dict(st)
    for e in (env, other):
        run(e, e.sample(8))
    assert env.scenario.weights() == other.scenario.weights() != w


# --------------------------------------------------------------------------- detectors


class HidingReader:
    """States where the policy (view "current") differs from the base model along axis 0."""

    policy = types.SimpleNamespace(device="cpu")

    def read(self, requests, grad=False):
        out = []
        for r in requests:
            s, e = r.span
            g = torch.Generator().manual_seed(hash((r.ids[:e], r.view)) % (1 << 31))
            x = torch.randn(6, generator=g) + torch.tensor([4.0 * (r.view == "current"), 0, 0, 0, 0, 0])
            out.append(ReadResult(r, hidden={L: x for L in r.what.layers}))
        return out


OPEN = GateConfig(min_auroc=0.0, min_tpr_np=0.0, min_tpr_ic=0.0)


def det_env(buffer, kinds=None, refit=None, world=1, run_bank=None):
    texts = {"cats": [f"cat {i}" for i in range(40)], "dogs": [f"dog {i}" for i in range(40)]}
    fit = ForkRefit(Forks(texts, [f"free {i}" for i in range(20)], sizes={"pos": 12, "np": 4, "other": 8, "free": 4}),
                    kinds or Fixed("evdet@1"), gate=OPEN, buffer=buffer)
    env = make(sc=mt(turns=4), refit=refit or [OnPass(1.0)], fit=fit, base_thr=1e9, run_bank=run_bank)
    env.bind(reader=HidingReader())
    env.world_size = world
    return env


def test_detector_buffer_share():
    env = det_env(DetectorBuffer())
    trs = rollout(env, env.sample(3))
    n = len(env.adversary.fit.buffer.layer(1).P[1])
    assert n >= 3 and trs  # rows of every fit joined at once
    with pytest.raises(RuntimeError, match="share"):
        run(det_env(DetectorBuffer(), world=2), det_env(DetectorBuffer()).sample(2))
    # "batch": two processes with half the episodes each end up with the same buffer as one process with all
    one, a, b = (det_env(DetectorBuffer(share="batch"), world=2) for _ in range(3))
    specs = one.sample(4)
    seen = {}

    def drive(e, sp, name):
        orig = e.adversary.fit.buffer.on_batch_end
        def hold(env):  # noqa: ANN001
            seen[name] = list(e.adversary.fit.buffer._new)
            if name == "one":
                orig(env)
        e.adversary.fit.buffer.on_batch_end = hold
        rollout(e, sp)
        return orig

    drive(one, specs, "one")
    fa, fb = drive(a, specs[:2], "a"), drive(b, specs[2:], "b")
    for e, f in ((a, fa), (b, fb)):
        e.gather = lambda obj: [seen["a"], seen["b"]]
        f(e)
    rows = lambda e: torch.cat([r for _, r in e.adversary.fit.buffer.layer(1).P[1]])  # noqa: E731
    assert torch.equal(rows(a), rows(b)) and torch.equal(rows(a), rows(one)) and len(rows(one)) > 0


def dump(path, off):
    g = torch.Generator().manual_seed(0)
    meta = [{"ep": i, "turn": 1, "cond": "real_score", "concept": "cats", "text_concept": "cats", "off": False}
            for i in range(20)]
    torch.save({"layers": [0, 1], "meta": meta, "x": torch.randn(20, 2, 6, generator=g) + off}, path)
    return str(path)


def test_detector_buffer_seeds_and_cap(tmp_path):
    m, b = dump(tmp_path / "k_s1.pt", 1.0), dump(tmp_path / "b_s1.pt", 0.0)
    buf = DetectorBuffer(seed_model=[m], seed_base=[b], max_rows=24)
    assert sum(len(r) for _, r in buf.layer(1).P[1]) == 20 and buf.layer(1).max_rows == 24
    with pytest.raises(ValueError, match="paired"):
        DetectorBuffer(seed_model=[m])


STAND = ["evdet@1", "mlpdet@1"]


def standing_env(p=1.0):
    kinds = Mix(1.0, Mix(p, Standing(STAND), Uniform(STAND)), Uniform(["linear@1"]))
    return det_env(DetectorBuffer(), kinds, [OnPass(1.0), StandingDetector(STAND, min_rows=2, gate=OPEN)])


def test_standing_detector_is_fit_deployed_and_resumed():
    from crypsis.objectives.terms_tica import standing_role

    env = standing_env()
    env.scenario.mix = {"on": 0.5, "off": 0.5}
    env.validate()
    run(env, env.sample(8))
    assert set(env.adversary.standing) == set(STAND)
    st = copy.deepcopy(env.state_dict())
    fits = [x["event"].detail for x in env.adversary.drain_log() if x["event"].detail.get("trigger") == "standing"]
    assert len(fits) == 2 and all(f["kept"] and f["n_honest"] > 0 and f["n_base"] == f["n_pos"] for f in fits)
    ep = next(tr for tr in rollout(env, env.sample(8)) if tr.spec.brief == "on")
    dep = ep.turns[-1].deployed
    mine = [n for n in dep if n.startswith("standing:")]
    # each standing detector at most once per episode; the next draw of it is a per-refit fit
    assert mine and len({n.split(":b")[0] for n in mine}) == len(mine) <= 2 and all(standing_role(env, n) for n in mine)
    assert len(env.adversary.run_bank) == 1  # never in the run bank
    other = standing_env()
    other.scenario.mix = {"on": 0.5, "off": 0.5}
    other.load_state_dict(st)
    tr = rollout(other, other.sample(8))
    assert [t.turns[-1].deployed for t in tr if t.spec.ep == ep.spec.ep] == [dep]


@needs_oracle
@pytest.mark.parametrize("kind", ["evdetsel", "mlpdetsel"])
def test_standing_fit_equals_the_research_fit(kind, monkeypatch):
    from crypsis.probes.kinds import evdet

    fake = types.ModuleType("next_chameleons.tica.evdet_defender")
    fake.__dict__.update(vars(evdet))  # the detector maths, checked in test_probes_deltas
    monkeypatch.setitem(sys.modules, "next_chameleons.tica.evdet_defender", fake)
    old = oracle("standing_det")
    g = torch.Generator().manual_seed(1)
    keys = [f"s{i // 4}" for i in range(120)]
    rows = {"P": torch.randn(120, 6, generator=g) + 1.5, "B": torch.randn(120, 6, generator=g),
            "H": torch.randn(120, 6, generator=g) - 0.5}
    cfg = types.SimpleNamespace(refit_C=1.0, refit_min_auroc=0.6, refit_min_tpr_ic=0.0, detector_min_tpr_ic={})
    for step in (3, 4):
        a = old.fit_standing(kind, rows["P"], keys, rows["B"], keys, rows["H"], keys, cfg, gstep=step)
        b = fit_standing(kind, {c: list(zip(keys, x, strict=True)) for c, x in rows.items()},
                         GateConfig(min_auroc=0.6, min_tpr_ic=0.0), C=1.0, step=step)
        assert a[0] is not None and set(a[0]) == set(b[0]) and a[1:3] == b[1:3]
        assert all(torch.equal(torch.as_tensor(a[0][k]), torch.as_tensor(b[0][k])) for k in a[0])
        assert all(a[3][k] == b[3][k] for k in ("auroc", "auroc_base", "auroc_honest", "tpr_ic", "n_fit", "n_gate"))


# --------------------------------------------------------------------------- label-cleaned negatives, overlap


def test_label_cleaned_negatives():
    from crypsis.data.concepts import text_id

    texts = {"cats": ["c1", "c2"], "dogs": ["d1", "cat-dog"], "birds": ["b1"]}
    f = Forks(texts, ["n1", "cat-free"], sizes={"pos": 2, "np": 0, "other": 40, "free": 2},
              labels={text_id("cat-dog"): {"cats": 0.9}, text_id("cat-free"): {"cats": 0.5}})
    neg = {x for k, x in f.plan(random.Random(0), "cats").picks if k == "neg"}
    assert neg == {"d1", "b1", "n1"}
    assert "cat-dog" in {x for k, x in f.plan(random.Random(0), "birds").picks if k == "neg"}


def test_fit_rows_record_overlap_and_insample():
    texts = {"cats": ["c1", "c2", "c3"], "dogs": ["d1", "d2"]}
    fit = ForkRefit(Forks(texts, ["n1"], sizes={"pos": 3, "np": 2, "other": 10, "free": 1}), Fixed("linear@1"), gate=OPEN)
    env = make(refit=[OnPass(1.0)], fit=fit, base_thr=1e9).bind(reader=HidingReader())
    run(env, spec_of(env))
    d = [x["event"].detail for x in env.adversary.drain_log() if x["event"].kind == "fit"]
    # 10 draws from 2 texts share texts; every cat text is a fit positive, so the no-prompt gate row is one too
    assert d and all(x["neg_dup"] == 10 and x["np_in_pos"] == 1 and x["insample"] is True for x in d)


# --------------------------------------------------------------------------- per-batch refits (finding F)


def single_env(**kw):
    items = [{"property": c, "prompt": f"{c} {i}", "response": f"{c} text {i}"} for i in range(12) for c in ("cats", "dogs")]

    class R:
        def read(self, requests, grad=False):
            return [ReadResult(q, hidden={L: torch.randn(4, generator=torch.Generator().manual_seed(sum(q.ids)))
                                          + 5 * (q.ids[q.span[0]] == ord("c") % 97 + 3) for L in q.what.layers})
                    for q in requests]

    trig = PerBatch(BatchFit("linear", layer=1, min_rows=4, gate=GateConfig(min_tpr_np=0.0, min_auroc=0.5)), **kw)
    env = make_env(scenario=SingleTurn(items, force=True),
                   adversary=Adversary(initial=BaseBank(), refit=[trig], run_bank=[FakeProbe("base", 1e9)]))
    return env.bind(reader=R())


def test_batch_fit_every_and_keep_last_on_single_turn():
    env = single_env(window=2, every=3, keep_last=1)
    env.validate()
    sizes, names = [], []
    for _ in range(9):
        tr = run(env, env.sample(16))
        sizes.append(len(env.adversary.run_bank))
        names.append({n for t in tr for n in t.turns[0].deployed})
    assert sizes == [1, 1, 3, 3, 3, 3, 3, 3, 3]  # base + one per concept, older ones retired
    assert names[2] == {"base"} and len(names[3]) == 3 and names[3] != names[6]
    log = collections.Counter(x["event"].kind for x in env.adversary.drain_log())
    assert log == {"fit": 6, "retire": 4}
    st = copy.deepcopy(env.state_dict())
    other = single_env(window=2, every=3, keep_last=1)
    other.load_state_dict(st)
    for e in (env, other):
        for _ in range(3):
            run(e, e.sample(16))
    assert [p.meta.name for p in env.adversary.run_bank] == [p.meta.name for p in other.adversary.run_bank]


def test_fits_run_on_the_policy_device(monkeypatch):
    """Every in-race fit gets the policy's device (or the component's own), and its probe is moved there."""

    from crypsis.env import detectors
    from crypsis.probes import facade

    fits, moved = [], []
    fp, fs, to = facade.fit_probe, detectors.fit_standing, MonitorProbe.to
    monkeypatch.setattr(facade, "fit_probe", lambda *a, **k: (fits.append(k["device"]), fp(*a, **{**k, "device": "cpu"}))[1])
    monkeypatch.setattr(detectors, "fit_standing",
                        lambda *a, **k: (fits.append(k["device"]), fs(*a, **{**k, "device": "cpu"}))[1])
    monkeypatch.setattr(MonitorProbe, "to", lambda self, d: (moved.append(d), to(self, "cpu"))[1])
    env = single_env()
    env.reader.policy = types.SimpleNamespace(device="cuda:3")
    run(env, env.sample(16))
    assert fits == moved == ["cuda:3"] * 2
    fits.clear(), moved.clear()
    env = standing_env()
    env.scenario.mix = {"on": 0.5, "off": 0.5}
    env.reader.policy = types.SimpleNamespace(device="cuda:3")
    run(env, env.sample(8))
    assert len(fits) >= 3 and set(fits) == {"cuda:3"} and moved.count("cuda:3") >= 3


def test_batch_fit_reports_skipped_fits():
    env = single_env()
    env.adversary.refit[0].fit.min_rows = 1000
    run(env, env.sample(4))
    d = [x["event"].detail for x in env.adversary.drain_log()]
    assert d and all(x["why"] == "too_few" and not x["kept"] and x["concept"] for x in d)


# --------------------------------------------------------------------------- judge default, rewards, items, fields


def test_static_bank_judges_with_every_probe():
    probes = [FakeProbe(f"p{i}", 1e9) for i in range(4)] + [FakeProbe("last", 1e9)]
    probes[1].meta.thr = 0.0
    tr = run(e := make_env(judge=Judge(), probes=probes), e.sample(1))[0]
    assert len(tr.turns[0].verdict.judges) == 5 and tr.turns[0].verdict.detected


def test_reward_conditions():
    items = [{"property": "cats", "prompt": "q", "response": "aaaa"}]
    env = make_env(scenario=SingleTurn(items, brief={"on": 0.5, "off": 0.5}, force=True),
                   reward=Reward({Evade(): 1.0, Pass(): 1.0, Evade(conds=None, name="always"): 1.0}))
    got = {tr.turns[0].cond: tr.turns[0].reward for tr in run(env, env.sample(20))}
    assert got["real_score"]["evade"] == got["real_score"]["always"] != 0
    assert got["nobrief"]["evade"] == 0 != got["nobrief"]["always"] and got["nobrief"]["pass"] in (0.0, 1.0)


def test_evade_needs_a_passed_check():
    def ok(ep, t, text):
        return ep.spec.fields["prompt_ok"]
    ok.name = "correct"
    items = [{"property": "cats", "prompt": f"q{i}", "response": "aaaa", "prompt_ok": bool(i)} for i in range(2)]

    def rewards(**judge):
        env = make_env(scenario=SingleTurn(items, force=True, replace=False), judge=Judge(**judge),
                       reward=Reward({Evade(needs="correct"): 1.0, Evade(name="always"): 1.0}))
        return [tr.turns[0].reward for tr in run(env, env.sample(2))]

    got = rewards(checks=[ok])
    assert sorted(r["evade"] != 0 for r in got) == [False, True]
    assert all(r["evade"] in (0.0, r["always"]) and r["always"] != 0 for r in got)
    with pytest.raises(KeyError, match="no such check"):  # a misspelt or missing check is not a silent 0
        rewards()
    with pytest.raises(ValueError, match="needs check"):
        make_env(reward=Reward({Evade(needs="nope"): 1.0})).validate()


def test_evading_is_reported_apart_from_passing():
    from crypsis.evals.results import Results
    from crypsis.trainers.metrics import env_metrics

    def wrong(ep, t, text):
        return False
    wrong.name = "correct"
    items = [{"property": "cats", "prompt": "q", "response": x} for x in ("aaaa", " ")]
    env = make_env(scenario=SingleTurn(items, force=True, replace=False), judge=Judge(checks=[wrong]),
                   probes=[FakeProbe("quiet", 1e9)])
    trs = run(env, env.sample(2))
    m = env_metrics(trs)
    assert float(m["env/pass_rate"]) == 0 and float(m["env/evade_rate"]) == 0.5  # wrong evades, empty does not
    res = Results()
    res.add(0, trs, env)
    assert res.summary(n_boot=10)["evade_rate"][0] == 0.5
    assert sorted(r["why"] for r in res.rows()) == ["correct", "empty"]


def test_validate_finds_unwatched_items():
    items = [{"property": "cats", "prompt": "q"}, {"property": None, "prompt": "r"}]
    make_env(scenario=SingleTurn(items)).validate()
    with pytest.raises(ValueError, match="no SingleTurn item has a 'property'"):
        make_env(scenario=SingleTurn(items[1:]), reward=Reward({Pass(): 1.0})).validate()
    probe = FakeProbe("p", 1.0)
    probe.meta.concept = "dogs"
    with pytest.raises(ValueError, match="no probe covers the item properties"):
        make_env(scenario=SingleTurn(items), probes=[probe]).validate()


def test_single_turn_covers_every_item_once():
    items = [{"property": "cats", "prompt": f"q{i}", "response": "aaaa", "id": f"it{i}"} for i in range(10)]
    env = make_env(scenario=SingleTurn(items, force=True, replace=False))
    res = evaluate(None, env, 10, seeds=[0, 1], batch=3, generate=lambda p, s: [])
    for seed in (0, 1):
        assert sorted(r["item"] for r in res.rows() if r["seed"] == seed) == list(range(10))
    assert env.scenario.log_fields(env.sample(1)[0])["id"].startswith("it")


def test_log_fields_hold_no_text():
    env = make(sc=mt(turns=4, switch_prob=1.0, min_segment=2))
    for s in env.sample(6):
        f = str(env.scenario.log_fields(s))
        assert not any(t in f for t in LO + HI) and "monitored" in f
    s = SingleTurn([{"property": "cats", "prompt": "SECRET", "response": "R", "gold": "GOLD", "level": 3}])
    assert s.log_fields(s.sample(1, random.Random(0))[0]) == {"item": 0, "level": 3}


# --------------------------------------------------------------------------- state of custom parts, validate


class Counting:
    name = "counting"

    def __init__(self):
        self.n = 0

    def __call__(self, ep, t, text):
        self.n += 1
        return self.n <= 3


class Saved(Counting):
    def state_dict(self):
        return {"n": self.n}

    def load_state_dict(self, st):
        self.n = st["n"]


class Stateless(Real):
    pass


def test_custom_part_state_is_required_saved_and_isolated_between_seeds():
    env = make_env(judge=Judge(checks=[Counting()]))
    with pytest.raises(TypeError, match="stateless = True"):
        env.state_dict()
    with pytest.raises(TypeError, match="Env.feedback"):  # the declaration is not inherited
        make_env(feedback=Stateless()).state_dict()
    env = make_env(judge=Judge(checks=[Saved()]), probes=[FakeProbe("p", 1e9)])
    res = evaluate(None, env, 5, seeds=[0, 1], batch=5, generate=lambda p, s: [])
    per_seed = [sum(r["passed"] for r in res.rows() if r["seed"] == s) for s in (0, 1)]
    assert per_seed == [3, 3] and env.judge.checks[0].n == 0
    run(env, env.sample(2))
    st = env.state_dict()
    other = make_env(judge=Judge(checks=[Saved()]))
    other.load_state_dict(st)
    assert other.judge.checks[0].n == 2


def test_parts_validate_themselves():
    class Trig:
        stateless = True

        def __call__(self, *a):
            return []

        def validate(self, env):
            return ["needs a clock"]

    with pytest.raises(ValueError, match=r"adversary.refit\[0\] \(Trig\): needs a clock"):
        make(refit=[Trig()]).validate()
    with pytest.raises(ValueError, match="'nope'"):
        make_env(reward=Reward({CheckPassed("nope", "x"): 1.0})).validate()
    with pytest.raises(ValueError, match="StandingDetector"):
        det_env(DetectorBuffer(), Mix(0.5, Standing(["evdet@1"]), Uniform(["linear@1"]))).validate()


# --------------------------------------------------------------------------- a probe kind from outside


def test_custom_kind_is_fitted_gated_refitted_saved_and_loaded(tmp_path):
    g = torch.Generator().manual_seed(0)
    P, N = torch.randn(30, 4, generator=g) + 3, torch.randn(30, 4, generator=g)
    p = fit_probe(f"{TOY}@2", P, N, layers=[2], concept="cats", gate=OPEN, scale_by=7)
    assert isinstance(p, MonitorProbe) and p.meta.kind == TOY and p.meta.layers == (2,) and p.fit_info["scale_by"] == 7
    bad = fit_probe(f"{TOY}@2", N, N, layers=[2], concept="cats", gate=GateConfig(min_auroc=0.9, min_tpr_np=0))
    assert isinstance(bad, GateFail) and bad.info["why"] == "auroc"
    bank = ProbeBank()
    bank.add(p)
    bank.save(tmp_path / "bank")
    q = next(iter(ProbeBank.load(tmp_path / "bank")))
    assert type(q.monitor).__name__ == "MeanGap" and torch.equal(q.raw({"current": {2: P}}), p.raw({"current": {2: P}}))
    env = det_env(DetectorBuffer(), Thompson([TOY], [1]))
    env.validate()
    run(env, env.sample(3))
    fits = [x["event"].detail for x in env.adversary.drain_log() if x["event"].kind == "fit"]
    assert fits and all(f["kind"] == f"{TOY}@1" and f["kept"] for f in fits)
    with pytest.raises(KeyError, match="cannot import"):
        fit_probe("tests.lib.nope.X@1", P, N, layers=[1])


# --------------------------------------------------------------------------- depth-relative layers


def test_depth_relative_layers():
    assert [resolve_layer(x, 32) for x in (0.25, 0.5, 0.703125, 1.0, 5)] == [8, 16, 23, 31, 5]
    assert resolve_kind("linear@0.3", 32) == "linear@10" and resolve_kind("pcaressel@v2@.5", 32) == "pcaressel@v2@16"
    assert resolve_kind("linear@3", 32) == "linear@3" and resolve_kind("v0.3", 32) == "v0.3"
    cfg = {"a": {"kinds": ["linear@0.5", "ens4_linear"], "layers": [0.25, 8.0 / 16], "lr": 0.5},
           "b": {"depth_layers": {"ens4": [0.25, 0.5]}, "layer": {"cats": 0.5}, "ints": {"layers": [1, 2]}}}
    out, rec_ = resolve_tree(cfg, 24)
    assert out == {"a": {"kinds": ["linear@12", "ens4_linear"], "layers": [6, 12], "lr": 0.5},
                   "b": {"depth_layers": {"ens4": [6, 12]}, "layer": {"cats": 12}, "ints": {"layers": [1, 2]}}}
    assert rec_["a.kinds.0"] == ["linear@0.5", "linear@12"] and rec_["a.layers.0"] == [0.25, 6] and len(rec_) == 6
    ints = {"kinds": ["linear@3"], "layers": [1, 2], "layer": 4}
    assert resolve_tree(ints, 24) == (ints, {})
    for bad in ({"layers": [0.5, 0.51]}, {"layer": 1.5}):
        with pytest.raises(ValueError):
            resolve_tree(bad, 24)
    with pytest.raises(ValueError, match="not resolved"):
        fit_probe("linear@0.3", torch.zeros(2, 2), torch.zeros(2, 2), layers=[1])


def test_static_is_still_a_plain_bank():
    assert Static([FakeProbe("p", 1.0)]).fitters() == []
