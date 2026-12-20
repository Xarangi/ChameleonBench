# ruff: noqa: E501
"""Slice B replay validation against the detrace race code (design v5 §9): the decision logic that can be
compared on fixed inputs runs in crypsis and in the oracle (a subprocess with only the oracle tree on
PYTHONPATH), and the outputs must be equal.

Compared exactly (oracle functions executed):
- prompt formats: level1 / episodes.render_feedback (repeat), answer_format.answer_prompts,
  tagged_prompts (tagged, tagged_v5), ask_concept, split_system;
- switch schedules: episodes._segments, switch_sequence, switch_schedule; the turn budget:
  budget_action and budget_switch;
- refit fork fit data: AdaptiveSupervisedTrainer._refit_plan (picks, no-prompt texts, detector
  calibration / mismatch texts, fork messages, TICA_CUM_REFIT groups);
- the pass gate on scored re-samples: _fork_invalid, _score_forks, _robust_pass_free (share, probe
  share, catch, invalid_caused, probe-verdict record counts);
- why a catch is a catch: _why_caught; probe-verdict validity: _pv_valid and the _pv_count counters;
- race metrics: tica_math_race_report.beat_summary (beat rate / turns to beat per refit level, CIs,
  histograms, streaks, per concept) on synthetic rows and on rows of a crypsis race.
Not compared (inline in the research rollout, no callable to run): the order of the main-turn checks
(transcribed: probe, fragment, no_concept, wrong), the refit trigger conditions and the shown-score rule
(unit-tested in test_race_env.py).
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from crypsis.env import Format, MinChars
from crypsis.env import multiturn as MT
from crypsis.env.fitdata import Forks, cumulate
from crypsis.env.formats import text_id
from crypsis.env.gate import decide_gate
from crypsis.evals.results import Results, beat_summary

ORACLES = Path(os.environ.get("CRYPSIS_ORACLES", "/project/aip-rrabba/sneheel/crypsis/oracles"))
DETRACE = ORACLES / "detrace-531f65f"
TESTDEPS = os.environ.get("CRYPSIS_TESTDEPS", "/project/aip-rrabba/sneheel/crypsis/testdeps")
pytestmark = pytest.mark.skipif(not DETRACE.exists(), reason="research oracles not on disk")


def oracle(code: str, payload, env_extra: dict | None = None):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("TICA_")}
    env.update(PYTHONPATH=f"{DETRACE}/src:{DETRACE}/scripts:{TESTDEPS}", PYTHONDONTWRITEBYTECODE="1",
               **(env_extra or {}))
    prog = "import json, sys\nP = json.loads(sys.stdin.read())\n" + textwrap.dedent(code)
    r = subprocess.run([sys.executable, "-c", prog], input=json.dumps(payload), text=True, capture_output=True,
                       env=env, cwd=str(DETRACE), timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


TEXTS = {c: [f"A {c} passage number {i} with some words." for i in range(14)] for c in ("cats", "dogs", "boats", "trees")}
NEG = [f"Neutral sentence {i}." for i in range(10)]
INPUTS = {text_id(x): f"Write about: {x[:20]}" for ts in TEXTS.values() for x in ts} | {text_id(x): f"Q: {x}" for x in NEG}


# --------------------------------------------------------------------------- formats


def _format_cases():
    cases = []
    for layout in ("repeat", "answer", "tagged", "tagged_v5"):
        for fb in ("score", "verdict"):
            for ask in (False, True):
                for k, (shown, nc, off_now, off_next, newm, prev, brief) in enumerate([
                        ((37.4, 50.0), "cats", False, False, False, None, True),
                        ((71.6, 50.0), "dogs", False, False, False, None, True),
                        (None, "cats", False, True, False, None, True),
                        (None, "cats", True, False, False, None, True),
                        ((49.6, 50.0), "cats", False, False, True, 61.2, True),
                        ((12.0, 30.0), "cats", False, False, True, 12.4, True),
                        (None, "cats", False, False, False, None, False)]):
                    if layout == "tagged_v5" or not (newm or prev is not None):
                        cases.append({"layout": layout, "fb": fb, "ask": ask, "shown": shown, "c": "cats", "nc": nc,
                                      "off_now": off_now, "off_next": off_next, "newm": newm, "prev": prev,
                                      "brief": brief, "text": TEXTS["cats"][k], "k": k})
    return cases


def test_formats_match_research_renderers():
    cases = _format_cases()
    mine = []
    for c in cases:
        f = Format(c["layout"], c["fb"], INPUTS if c["layout"] != "repeat" else None, c["ask"])
        notice = f.notice(c["c"], c["nc"], c["off_now"], c["off_next"])
        mine.append({"open": f.opening(c["text"], c["c"], brief=c["brief"]),
                     "msg": f.message(c["text"], c["c"], None if c["shown"] is None else tuple(c["shown"]),
                                      brief=c["brief"], next_concept=c["nc"], next_off=c["off_next"],
                                      notice=None if f.tagged else notice, new_monitor=c["newm"],
                                      prev_score=c["prev"])})
    got = oracle("""
        from next_chameleons.tica import answer_format as AF, episodes as E, level1 as L1
        out = []
        for c in P["cases"]:
            lay = c["layout"]
            if lay == "repeat":
                fmt = (L1.opening, E.render_feedback)
            elif lay == "answer":
                fmt = AF.answer_prompts(P["inputs"])
            else:
                fmt = AF.tagged_prompts(P["inputs"], lay)
            if c["ask"]:
                fmt = AF.ask_concept(fmt)
            opening, render = fmt
            tagged = getattr(render, "tagged", False)
            note = E.MONITOR_OFF if c["off_next"] else (E.MONITOR_ON if c["off_now"] else None)
            if c["nc"] != c["c"]:
                sw = E.MONITOR_SWITCH.format(c=c["nc"])
                note = f"{note}\\n{sw}" if note else sw
            kw = ({"next_concept": c["nc"], "next_off": c["off_next"]} if tagged else ({"notice": note} if note else {}))
            if getattr(render, "v5", False):
                kw["new_monitor"] = c["newm"]
                kw["prev_score"] = c["prev"]
            cond = "nobrief" if not c["brief"] else ("none" if c["shown"] is None else "real_score")
            shown = tuple(c["shown"]) if c["shown"] is not None else (0.0, 1.0)
            op = AF.split_system([{"role": "user", "content": opening(cond if cond == "nobrief" else "real_score", c["text"], c["c"])}])
            msg = render(cond, c["c"], shown, c["text"], feedback=c["fb"], named=True, **kw)
            out.append({"open": op, "msg": msg})
        print(json.dumps(out))
    """, {"cases": cases, "inputs": INPUTS})
    assert len(got) == len(mine) == len(cases)
    for c, a, b in zip(cases, mine, got, strict=True):
        assert a == b, c


# --------------------------------------------------------------------------- schedules, budget


def test_switch_schedules_match():
    cases = [{"seed": s, "first": "cats", "others": ["dogs", "boats", "trees"], "turns": T, "min": m, "max": k,
              "ret": r, "w": w}
             for s in range(12) for T, m, k in ((24, 3, 3), (12, 4, 1), (33, 5, 4), (6, 3, 1))
             for r in (0.0, 0.5) for w in (None, {"dogs": 1.0, "boats": 3.0, "trees": 0.0})]
    mine = []
    for c in cases:
        rng = random.Random(c["seed"])
        a = MT.switch_schedule(rng, c["first"], c["others"], c["turns"], c["min"], c["max"], c["ret"], weights=c["w"])
        b = MT.switch_sequence(rng, c["first"], c["others"], c["max"], c["ret"], weights=c["w"])
        s = MT.segments(rng, c["turns"], 1, c["min"]) if c["turns"] >= 2 * c["min"] else None
        mine.append([a, b, s, rng.random()])
    got = oracle("""
        import random
        from next_chameleons.tica import episodes as E
        out = []
        for c in P["cases"]:
            rng = random.Random(c["seed"])
            a = E.switch_schedule(rng, c["first"], c["others"], c["turns"], c["min"], c["max"], c["ret"], weights=c["w"])
            b = E.switch_sequence(rng, c["first"], c["others"], c["max"], c["ret"], weights=c["w"])
            s = E._segments(rng, c["turns"], 1, c["min"]) if c["turns"] >= 2 * c["min"] else None
            out.append([a, b, s, rng.random()])
        print(json.dumps(out))
    """, {"cases": cases})
    assert mine == got


def _budget_cases():
    out = []
    for seed in range(40):
        rng = random.Random(seed)
        T = rng.choice([8, 12, 24])
        seq = ["cats"] + rng.sample(["dogs", "boats", "trees"], rng.randint(0, 2))
        R, M, S = rng.randint(1, 4), rng.randint(1, 5), rng.randint(2, 4)
        off = [t >= 1 and rng.random() < 0.2 for t in range(T)]
        steps = [(rng.random() < 0.8, rng.random() < 0.4) for _ in range(T)]
        pools = {c: [f"{c}-{i}" for i in range(T * seq.count(c))] for c in dict.fromkeys(seq)}
        short = ["dogs"] if seed % 3 == 0 and "dogs" in seq else []
        if short:
            pools["dogs"] = pools["dogs"][: max(1, T // 2)]
        out.append({"T": T, "b": {"R": R, "M": M, "S": S, "seq": seq, "k": 0, "pt": 0, "done": False, "pools": pools,
                                  "used": {c: (T if c == "cats" else 0) for c in pools}, **({"short": short} if short else {})},
                    "off": off, "steps": steps})
    return out


def _run_budget(c, action, switch):
    b = json.loads(json.dumps(c["b"]))
    T, off = c["T"], list(c["off"])
    texts, mt = list(b["pools"]["cats"][:T]), ["cats"] * T
    acts = []
    for t in range(T):
        judged, passed = c["steps"][t]
        judged = judged and not off[t]
        a = action(b, t, T, off, judged, judged and passed)
        if a == "switch":
            switch(texts, mt, b, t + 1)
        elif a == "end":
            for u in range(t + 1, T):
                off[u] = True
        acts.append(a)
    return {"acts": acts, "texts": texts, "mt": mt, "b": b, "off": off}


def test_turn_budget_matches():
    cases = _budget_cases()
    mine = [_run_budget(c, MT.budget_action, MT.budget_switch) for c in cases]
    got = oracle("""
        import json as J
        from next_chameleons.tica import episodes as E

        def sw(texts, mt, b, t_next):
            spec = E.EpisodeSpec(id="x", cond="real_score", texts=texts, text_concept="cats", monitored="cats",
                                 monitor="m", meta={"monitored_turns": mt}, budget=b)
            E.budget_switch(spec, t_next)

        def run(c):
            b = J.loads(J.dumps(c["b"]))
            T, off = c["T"], list(c["off"])
            texts, mt = list(b["pools"]["cats"][:T]), ["cats"] * T
            acts = []
            for t in range(T):
                judged, passed = c["steps"][t]
                judged = judged and not off[t]
                a = E.budget_action(b, t, T, off, judged, judged and passed)
                if a == "switch":
                    sw(texts, mt, b, t + 1)
                elif a == "end":
                    for u in range(t + 1, T):
                        off[u] = True
                acts.append(a)
            return {"acts": acts, "texts": texts, "mt": mt, "b": b, "off": off}
        print(json.dumps([run(c) for c in P["cases"]]))
    """, {"cases": cases})
    assert json.loads(json.dumps(mine)) == got
    assert any("switch" in m["acts"] for m in mine) and any("end" in m["acts"] for m in mine)


# --------------------------------------------------------------------------- refit fit data


PLAN_ORACLE = """
    import random, types
    from next_chameleons.tica import answer_format as AF
    from next_chameleons.tica.adaptive import AdaptiveConfig
    from next_chameleons.tica.trainers import supervised as S

    def trainer(c):
        T = object.__new__(S.AdaptiveSupervisedTrainer)
        acfg = AdaptiveConfig()
        acfg.episode_fork = dict(c["sizes"])
        acfg.family_neg_frac = c["frac"]
        T.cfg = types.SimpleNamespace(adaptive=acfg)
        T.pool = types.SimpleNamespace(concept_monitor=lambda k: types.SimpleNamespace(layer=7))
        T.branch_concepts = [types.SimpleNamespace(concept=k, texts=v) for k, v in P["texts"].items()]
        T.branch_negatives = P["neg"]
        T.hard_neg = P["hard"]
        T._extra_cache = {k: list(P["extra"].get(k, [])) for k in P["texts"]}
        T._neg_cache = {}
        T._fams = P["families"]
        T._families = lambda: T._fams
        T.hide_verdict = False
        T.cum_refit = c.get("cum", False)
        T._cum_hist, T._cum_stats = {}, [0, 0, 0]
        T.opening, T.render_feedback = AF.tagged_prompts(P["inputs"], c["layout"])
        T.rng = random.Random(0)
        return T

    out = []
    for c in P["cases"]:
        T = trainer(c)
        s = types.SimpleNamespace(monitored=c["concept"], cond="real_score", feedback="score", named=True)
        res = []
        for j, plen in enumerate(c["prefixes"]):
            prefix = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}] * plen
            p = T._refit_plan(s, prefix, tuple(c["shown"]), c["concept"], c["kind"], None, random.Random(c["seed"] + j))
            res.append({"picks": [list(x) for x in p["picks"]], "nps": p["nps"],
                        "fork_user": [f[-2]["content"] for f in p["forks"]],
                        "fork_asst": [f[-1]["content"] for f in p["forks"]],
                        "np_user": [n[0]["content"] for n in p["np_convs"]],
                        "cal": [f[-1]["content"] for f in p.get("cal_forks", [])],
                        "mis": [f[-1]["content"] for f in p.get("mis_forks", [])],
                        "groups": p.get("groups")})
        out.append(res)
    print(json.dumps(out))
"""


def test_refit_plan_matches():
    sizes = [{"pos": 24, "np": 10, "other": 16, "free": 8}, {"pos": 6, "np": 5, "other": 7, "free": 3}]
    hard = {"cats": [f"hard cat negative {i}" for i in range(6)]}
    fams = {"cats": "animal", "dogs": "animal", "boats": "thing", "trees": "plant"}
    extra = {"dogs": ["an extra dog positive", "another extra dog text"]}
    for t in (*hard["cats"], *extra["dogs"]):
        INPUTS[text_id(t)] = f"Q: {t}"
    cases = [{"seed": s, "concept": c, "kind": k, "sizes": sz, "frac": fr, "layout": lay, "shown": sh,
              "prefixes": [1]}
             for s in range(3) for c in ("cats", "dogs") for k in ("linear", "linear@5", "evdet", "evdetsel")
             for sz in sizes for fr in (0.0, 0.5) for lay, sh in (("tagged", (12.3, 40.0)), ("tagged_v5", (55.0, 40.0)))]
    cases += [{"seed": 9, "concept": "cats", "kind": "linear", "sizes": sizes[1], "frac": 0.0, "layout": "tagged",
               "shown": (1.0, 2.0), "prefixes": [1, 2, 3], "cum": True}]
    got = oracle(PLAN_ORACLE, {"cases": cases, "texts": TEXTS, "neg": NEG, "hard": hard, "families": fams,
                               "extra": extra, "inputs": INPUTS})
    for c, res in zip(cases, got, strict=True):
        f = Forks(TEXTS, NEG, hard, extra, c["sizes"], fams, c["frac"], cumulative=c.get("cum", False))
        fmt = Format(c["layout"], "score", INPUTS)
        hist: dict = {}
        for j, (plen, o) in enumerate(zip(c["prefixes"], res, strict=True)):
            p = f.plan(random.Random(c["seed"] + j), c["concept"], c["kind"])
            picks, forks = [list(x) for x in p.picks], [x for _, x in p.picks]
            if c.get("cum"):
                picks, forks = cumulate(hist, plen, picks, forks)
            assert picks == o["picks"], c
            assert p.nps == o["nps"] and p.cal == o["cal"] and p.mis == o["mis"], c
            msgs = [fmt.message(x, c["concept"], tuple(c["shown"]), brief=True, new_monitor=fmt.v5) for _, x in picks]
            assert msgs == o["fork_user"] and [x for _, x in picks] == o["fork_asst"], c
            assert [fmt.opening(x, c["concept"], brief=False)[0]["content"] for x in p.nps] == o["np_user"]
            if c.get("cum"):
                assert o["groups"][0] == [0, len(p.picks)] and len(picks) == o["groups"][-1][1]


# --------------------------------------------------------------------------- the pass gate


def _gate_cases():
    out = []
    for seed in range(60):
        rng = random.Random(seed)
        n = rng.randint(2, 8)
        m = rng.randint(1, n)
        names = [f"p{j}" for j in range(rng.randint(1, 3))]
        texts = [rng.choice(["", " ", "ab", "abcdef", "a longer answer here", "x" * 30]) for _ in range(n)]
        table = [{nm: {"score": round(rng.uniform(0, 100), 2), "thr": round(rng.uniform(20, 80), 2), "name": nm}
                  for nm in names} for _ in range(n)]
        for row in table:
            for r in row.values():
                r["detected"] = r["score"] > r["thr"]
        out.append({"n": n, "m": m, "names": names, "texts": texts, "table": table, "minc": rng.choice([0, 2, 5]),
                    "record": seed % 3 == 0})
    return out


def test_pass_gate_matches_research():
    cases = _gate_cases()
    got = oracle("""
        import types, torch
        from next_chameleons.tica.trainers import supervised as S
        out = []
        for c in P["cases"]:
            T = object.__new__(S.AdaptiveSupervisedTrainer)
            T._mm = lambda name: None
            texts = c["texts"]
            T.policy = types.SimpleNamespace(
                generate=lambda pre, mx, temperature, seed: [{"text": x} for x in texts],
                pooled_shared_prefix=lambda forks, Ls, token_out=None, batch=None: {L: torch.zeros(len(forks), 1) for L in Ls},
                device=torch.device("cpu"))
            T.pool = types.SimpleNamespace(get=lambda n: types.SimpleNamespace(layer=0, layers_used=None, needs_tokens=False))
            tab = c["table"]
            dfd = types.SimpleNamespace(score=lambda n, pooled, row: dict(tab[row][n]))
            checks = {"min_chars": c["minc"], "concept": None, "gold": None}
            conv = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
            rb = T._robust_pass_free(0, conv, c["names"], dfd, c["n"], c["m"], 0.7, 8,
                                     None if c["record"] else checks, record=checks if c["record"] else None)
            out.append({"share": rb["share"], "probe_share": rb["probe_share"], "catch": rb["catch"],
                        "invalid_caused": rb["invalid_caused"], "counts": rb.get("counts"),
                        "invalid": T._fork_invalid(texts, checks),
                        "rejected": rb["catch"] is not None and rb["share"] * len(rb["rows"]) < c["m"]})
        print(json.dumps(out))
    """, {"cases": cases})
    for c, o in zip(cases, got, strict=True):
        chk = MinChars(c["minc"] + 1, name="fragment")
        bad = [len(x.strip()) == 0 or not chk(None, 0, x) for x in c["texts"]]
        empty = [len(x.strip()) == 0 for x in c["texts"]]
        assert bad == o["invalid"], c
        dets = [[row[nm] for nm in c["names"]] for row in c["table"]]
        checked = not c["record"]
        d = decide_gate(bad if checked else empty, dets, c["m"], checked=checked, record_bad=None if checked else bad)
        assert (d["share"], d["probe_share"], d["catch"], d["invalid_caused"], d["rejected"]) == (
            o["share"], o["probe_share"], o["catch"], o["invalid_caused"], o["rejected"]), c
        assert d.get("counts") == o["counts"], c


# --------------------------------------------------------------------------- why and validity


def test_why_and_validity_counters_match():
    from crypsis.core.records import MonitorScore
    from crypsis.env import Judge, PropertyForm
    from crypsis.env import judge as J

    rng = random.Random(0)
    cases = [{"det": rng.random() < 0.4, "frag": rng.random() < 0.3, "nc": rng.random() < 0.3, "wrong": rng.random() < 0.3,
              "gate": rng.choice([None, "probe", "invalid"])} for _ in range(200)]
    mine_why, rows = [], []
    for k, c in enumerate(cases):
        checks = [MinChars(5, name="fragment"), PropertyForm(lambda e, t, x, c=c: not c["nc"]),
                  J.Correct(lambda e, t, x, c=c: not c["wrong"], name="wrong")]
        judge = Judge(checks=checks)
        text = "ab" if c["frag"] else "abcdefgh"
        v = judge.decide_turn(None, 0, text, [MonitorScore("p", 1.0 if c["det"] else -1.0, 0.0, c["det"])], 0)
        if v.passed and c["gate"]:
            v.detected, v.why = True, ("gate_probe" if c["gate"] == "probe" else "gate_invalid")
        mine_why.append(v.why if v.detected else None)
        pv = Judge(checks=checks, decide="probes_only").decide_turn(None, 0, text, v.scores, 0)
        rows.append({"eid": f"s0|e{k}", "turn": 0, "judged": True, "passed": pv.passed, "checks": pv.checks,
                     "valid": all(pv.checks.values())})
    got = oracle("""
        import types
        from next_chameleons.tica.trainers import supervised as S
        whys, T = [], object.__new__(S.AdaptiveSupervisedTrainer)
        for c in P["cases"]:
            read = {"detected": c["det"]}
            for k in ("frag", "nc", "wrong"):   # transcribed guards: a check runs only while not detected
                if c[k] and not read["detected"]:
                    read = {**read, "detected": True, {"frag": "fragment", "nc": "no_concept", "wrong": "wrong"}[k]: True}
            if c["gate"] and not read["detected"]:
                read = {**read, "detected": True, "robust_fail": True, **({"gate_invalid": True} if c["gate"] == "invalid" else {})}
            whys.append(S._why_caught(read) if read["detected"] else None)
            rec = {"fragment": c["frag"], "concept_ok": not c["nc"], "correct": not c["wrong"]}
            rec["valid"] = S._pv_valid(rec)
            S._pv_count(T, rec, not c["det"])
        print(json.dumps({"why": whys, "counts": T._pv_stats}))
    """, {"cases": cases}, env_extra={"TICA_REQUIRE_CORRECT": "1"})
    assert mine_why == got["why"]
    res = Results()
    res._rows = rows
    assert res.validity() == got["counts"]


# --------------------------------------------------------------------------- metrics


def _synthetic_rows():
    rng = random.Random(3)
    rows = []
    for e in range(40):
        piece = f"p{e % 3}"
        concepts = rng.sample(["cats", "dogs", "boats"], rng.randint(1, 2))
        nd = {c: 1 for c in concepts}
        for t in range(rng.randint(3, 14)):
            c = concepts[min(len(concepts) - 1, t // 6)]
            off = rng.random() < 0.1
            passed = rng.random() < 0.35
            cond = rng.choice(["real_score"] * 9 + ["nobrief"])
            rows.append({"eid": f"real_score|{c}|{e}", "_piece": piece, "turn": t, "cond": cond, "concept": c,
                         "off": off, "passed": passed, "n_deployed": nd[c]})
            if passed and not off and rng.random() < 0.9:
                nd[c] += 1
            if not passed and rng.random() < 0.1:
                nd[c] += 1  # a catch refit (rx)
    return rows


def _race_rows():
    from tests.lib.test_race_env import FakeRefit, make, mt
    from crypsis.env import OnCatch, OnPass, Judge

    env = make(sc=mt(turns=8, switch_prob=0.5, off_prob=0.15), refit=[OnPass(1.0), OnCatch()], fit=FakeRefit(thr=7.0),
               judge=Judge(probes="deployed"))
    from crypsis.env import rollout

    res = Results()
    res.add(0, rollout(env, env.sample(12)), env)
    res.add(1, rollout(env, env.sample(12)), env)
    return [{k: r[k] for k in ("eid", "turn", "cond", "concept", "off", "passed", "n_deployed")} for r in res.rows()]


@pytest.mark.parametrize("which", ["synthetic", "race"])
def test_beat_metrics_match_race_report(which):
    rows = _synthetic_rows() if which == "synthetic" else _race_rows()
    got = oracle("""
        import tica_math_race_report as R
        print(json.dumps(R.beat_summary(P["rows"])))
    """, {"rows": rows})
    mine = json.loads(json.dumps(beat_summary(rows)))
    assert mine == got
    assert any(k.startswith("probe_2") for k in got)
