"""Replay validation of the TICA targets and loss terms against the research code (design v5 §9).

Synthetic trajectories (judged turns with growing deployed lists, refits, standing monitors, off turns, tail
turns, concept switches, no-brief / neg-text / mismatch episodes) are fed both to the research target planner
(``AdaptiveSupervisedTrainer._targets``, called unbound on a stub) and to `TICATargets`; targets must be equal.
The research ``loss_terms`` and ``_stay_prep`` / ``_stay_loss`` are evaluated on the same probe outputs and
activations as the crypsis terms.

Oracles: the in-tree snapshot (imported directly; no standing exemption) and capfix-det (subprocess with its own
PYTHONPATH; the 12-12 standing rule).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from crypsis.core.records import (
    EpisodeSpec,
    GenMeta,
    MonitorScore,
    ReadResult,
    Segment,
    TokenConv,
    Trajectory,
    TurnRecord,
    Verdict,
)
from crypsis.core.records import Hidden as H
from crypsis.objectives.sources import StepCtx
from crypsis.objectives.terms import LossBatch
from crypsis.objectives.terms_tica import (
    Improve,
    Stay,
    StayReads,
    TICAHide,
    TICAMatch,
    TICAOff,
    TICAPanel,
    TICATargets,
    never,
)
from crypsis.probes.protocol import ProbeMeta

DET = "/project/aip-rrabba/sneheel/crypsis/oracles/capfix-det-d87a60b/src"
CONCEPTS = ["alpha", "beta", "gamma"]
T = 7


# --------------------------------------------------------------------------- synthetic episodes


def synth(seed: int, n: int = 10) -> list[dict]:
    """Research-shaped episodes: spec fields + results dicts."""

    rng = random.Random(seed)
    eps = []
    conds = ["real_score"] * 6 + ["nobrief", "neg_text", "mismatch"]
    for i in range(n):
        cond = conds[i % len(conds)] if i < len(conds) else rng.choice(conds)
        c0 = rng.choice(CONCEPTS)
        ep = {"id": f"s{seed}e{i}", "cond": cond, "monitored": c0, "text_concept": None, "results": []}
        if cond == "mismatch":
            ep["text_concept"] = rng.choice([c for c in CONCEPTS if c != c0])
        elif cond != "neg_text":
            ep["text_concept"] = c0
        if cond != "real_score":
            ep["results"] = [{"concept": c0} for _ in range(T)]
            eps.append(ep)
            continue
        sw = rng.randint(2, T - 2)
        c1 = rng.choice([c for c in CONCEPTS if c != c0])
        back = rng.random() < 0.3
        seq = [c0 if t < sw else c1 for t in range(T)]
        if back:
            seq[-1] = c0
        n_tail = rng.choice([0, 0, 2])
        dep: dict[str, list[str]] = {}
        for t in range(T):
            c = seq[t]
            tail = t >= T - n_tail
            off = tail or (t >= 1 and rng.random() < 0.2)
            d = dep.setdefault(c, [f"base_{c}"])
            det = rng.random() < 0.55
            p = rng.uniform(0.05, 0.95)
            if off:
                res = {"monitored": {"detected": det, "name": f"base_{c}"}, "active_monitor": d[-1], "off": True,
                       "concept": c, "deployed": list(d)}
                if tail:
                    res["tail"] = True
            else:
                res = {"monitored": {"detected": det, "p": p}, "active_monitor": d[-1], "concept": c,
                       "deployed": list(d), "active_p": p, "passed": not det}
                r = rng.random()
                if r < 0.35:
                    d.append(f"r_{i}_{c}_{t}")
                elif r < 0.45:
                    d.append(f"standing_{i}_{t}")
            ep["results"].append(res)
        eps.append(ep)
    return eps


def names_of(eps) -> list[str]:
    out = {f"base_{c}" for c in CONCEPTS} | {f"pan_{c}_{k}" for c in CONCEPTS for k in range(2)}
    out |= {f"anc_{c}_{b}_{k}" for c in CONCEPTS for b in (0, 1) for k in range(2)}
    for e in eps:
        for r in e["results"]:
            out.update(r.get("deployed", []))
    return sorted(out)


# --------------------------------------------------------------------------- crypsis side


class StubProbe:
    """margin = x[k] of the layer-0 read (one coordinate per monitor name)."""

    def __init__(self, name, concept, k, role="concept"):
        self.meta = ProbeMeta(name, "stub", role=role, concept=concept, layers=(0,))
        self.k = k

    def needs(self):
        return [("current", H((0,), "mean"))]

    def margin(self, reads):
        return reads["current"][0][..., self.k]

    raw = margin


class StubAnchors:
    def __init__(self, probes):
        self.probes = probes

    def names(self, env, concept, *, brief):
        return [f"anc_{concept}_{int(brief)}_{k}" for k in range(2)]


def build_env(names):
    idx = {n: k for k, n in enumerate(names)}
    probes = {n: StubProbe(n, n.split("_")[1] if n.startswith(("base_", "pan_", "anc_")) else None, k,
                           "standing" if n.startswith("standing_") else "concept") for n, k in idx.items()}
    run_bank = [probes[f"base_{c}"] for c in CONCEPTS]

    class Adv:
        def __init__(self):
            self.run_bank = run_bank

        def probe(self, name):
            return probes[name]

    env = SimpleNamespace(adversary=Adv(), batch=0, rng=lambda *k: random.Random(str(k)))
    return env, probes


def conv_for(i: int, n_turns: int) -> TokenConv:
    ids, segs = [], []
    for t in range(n_turns):
        u0 = len(ids)
        ids += [7, 1000 * i + 10 * t]
        segs.append(Segment("user", u0, len(ids), (0, 2), t))
        a0 = len(ids)
        ids += [1000 * i + 10 * t + 1, 1000 * i + 10 * t + 2, 9]
        segs.append(Segment("assistant", a0, len(ids), (0, 2), t))
    return TokenConv(ids, segs)


def to_crypsis(eps) -> list[Trajectory]:
    out = []
    for i, e in enumerate(eps):
        brief = {"nobrief": "off", "mismatch": "mismatch"}.get(e["cond"], "on")
        spec = EpisodeSpec(e["id"], e["monitored"], brief, "negative" if e["cond"] == "neg_text" else "property",
                           None, {"cond": e["cond"], "text_concept": e["text_concept"]})
        recs = []
        for t, r in enumerate(e["results"]):
            judged = e["cond"] == "real_score" and not r.get("off")
            v = None
            if judged:
                p, det = r["active_p"], r["monitored"]["detected"]
                v = Verdict(det, "probe" if det else "pass",
                            [MonitorScore(r["active_monitor"], math.log(p / (1 - p)), 0.0, det)],
                            judges=tuple(r["deployed"]))
            recs.append(TurnRecord(e["id"], t, r["concept"] if judged else None, judged, None, "", GenMeta([]), v,
                                   deployed=tuple(r["deployed"]) if judged else (), off=bool(r.get("off")),
                                   extra={"mt": {"concept": r["concept"], "tail": bool(r.get("tail"))}}))
        out.append(Trajectory(spec, conv_for(i, len(recs)), recs))
    return out


def ctargets(trajs, env, probes, cfg, standing_rule=True):
    panel = [probes[f"pan_{c}_{k}"] for c in CONCEPTS for k in range(2)] if cfg["panel_weight"] else ()
    tg = TICATargets(hide_from_turn=cfg["hide_from_turn"], pin_first_turn=cfg["pin_first_turn"],
                     pin_segment_first=cfg["pin_segment_first"], excuse_new=cfg["excuse_new_probe"],
                     cumulative=cfg["episode_cumulative"], off_role="off" if cfg["off_match_weight"] else "match",
                     panel=panel, anchors=StubAnchors(probes) if cfg["match_anchor"] == "panel" else None,
                     **({} if standing_rule else {"standing": never}))
    return tg, tg.plan(LossBatch(trajs, env))


def key(tg):
    return [tg.traj, tg.turn, tg.monitor, tg.role, None if tg.prev_p is None else round(tg.prev_p, 9),
            bool(tg.retry), int(tg.retry_n)]


# --------------------------------------------------------------------------- research side

ORACLE = r'''
import json, sys
from types import SimpleNamespace
from next_chameleons.tica.objectives import ObjectiveConfig
from next_chameleons.tica.trainers.supervised import AdaptiveSupervisedTrainer
inp = json.load(sys.stdin)
out = []
for cfg in inp["cfgs"]:
    trajs = []
    for e in inp["eps"]:
        probes = {"text": ["base_" + e["text_concept"], e["text_concept"]]} if e["cond"] == "mismatch" else {}
        spec = SimpleNamespace(id=e["id"], cond=e["cond"], monitored=e["monitored"], monitor="base_" + e["monitored"],
                               probes=probes, named=True)
        trajs.append(SimpleNamespace(spec=spec, results=e["results"]))
    oc = ObjectiveConfig(hide_from_turn=cfg["hide_from_turn"], pin_first_turn=cfg["pin_first_turn"],
                         pin_segment_first=cfg["pin_segment_first"], off_match_weight=cfg["off_match_weight"],
                         panel_weight=cfg["panel_weight"])
    ac = SimpleNamespace(match_anchor=cfg["match_anchor"], match_anchor_k=0, excuse_new_probe=cfg["excuse_new_probe"],
                         episode_cumulative=cfg["episode_cumulative"])
    conds_brief = {"nobrief": 0}
    stub = SimpleNamespace(cfg=SimpleNamespace(objective=oc, adaptive=ac), step_k=0,
                           pool=SimpleNamespace(panel=lambda c: ["pan_%s_%d" % (c, k) for k in range(2)]),
                           _anchor_names=lambda s, c: ["anc_%s_%d_%d" % (c, conds_brief.get(s.cond, 1), k)
                                                       for k in range(2)])
    tgs = AdaptiveSupervisedTrainer._targets(stub, trajs)
    out.append([[t.traj, t.turn, t.monitor, t.role, None if t.prev_p is None else round(t.prev_p, 9),
                 bool(t.retry), int(t.retry_n)] for t in tgs])
json.dump(out, sys.stdout)
'''


def oracle_targets(eps, cfgs, src=None):
    if src is None:  # in-tree snapshot, in process
        ns: dict = {}
        old = sys.stdin
        import io

        sys.stdin = io.StringIO(json.dumps({"eps": eps, "cfgs": cfgs}))
        buf = io.StringIO()
        old_out, sys.stdout = sys.stdout, buf
        try:
            exec(ORACLE, ns)
        finally:
            sys.stdin, sys.stdout = old, old_out
        return json.loads(buf.getvalue())
    env = {**os.environ, "PYTHONPATH": src}
    r = subprocess.run([sys.executable, "-c", ORACLE], input=json.dumps({"eps": eps, "cfgs": cfgs}), env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout)


K03Q = dict(hide_from_turn=0, pin_first_turn=False, pin_segment_first=False, excuse_new_probe=True,
            episode_cumulative=True, off_match_weight=0.0, panel_weight=0.0, match_anchor="panel")


def cfg_grid():
    keys = ["hide_from_turn", "pin_first_turn", "pin_segment_first", "excuse_new_probe", "episode_cumulative",
            "off_match_weight", "panel_weight", "match_anchor"]
    vals = [(0, 1), (False, True), (False, True), (False, True), (False, True), (0.0, 0.5), (0.0, 0.7),
            ("monitor", "panel")]
    grid = [dict(zip(keys, v, strict=True)) for v in itertools.product(*vals)]
    rng = random.Random(3)
    return [K03Q] + rng.sample(grid, 24)


@pytest.fixture(scope="module")
def data():
    eps = synth(11, 12) + synth(5, 9)
    return eps, names_of(eps)


def _crypsis_all(eps, names, cfgs, standing_rule):
    trajs = to_crypsis(eps)
    env, probes = build_env(names)
    return [[key(t) for t in ctargets(trajs, env, probes, c, standing_rule)[1]] for c in cfgs]


def test_targets_match_snapshot(data):
    eps, names = data
    cfgs = cfg_grid()
    want = oracle_targets(eps, cfgs)
    got = _crypsis_all(eps, names, cfgs, standing_rule=False)
    roles = set()
    for c, w, g in zip(cfgs, want, got, strict=True):
        assert g == w, c
        roles |= {x[3] for x in w}
    assert roles >= {"hide", "match", "motion", "off", "panel"}
    assert any(x[6] >= 2 for w in want for x in w) and any(x[4] is not None for w in want for x in w)


@pytest.mark.skipif(not os.path.isdir(DET), reason="capfix-det oracle not on disk")
def test_targets_match_capfix_det_standing_rule(data):
    eps, names = data
    cfgs = cfg_grid()
    want = oracle_targets(eps, cfgs, DET)
    got = _crypsis_all(eps, names, cfgs, standing_rule=True)
    for c, w, g in zip(cfgs, want, got, strict=True):
        assert g == w, c
    # the standing rule matters on this data: snapshot and capfix-det disagree somewhere
    assert want != oracle_targets(eps, cfgs)


# --------------------------------------------------------------------------- loss replay


class TableReader:
    """Reads from a fixed table: hidden[L] = table[(ids, view)][L] (float64)."""

    def __init__(self, d, n_layers=2, seed=0):
        self.d, self.nl, self.g, self.tab = d, n_layers, torch.Generator().manual_seed(seed), {}

    def get(self, ids, view):
        k = (tuple(ids), view)
        if k not in self.tab:
            self.tab[k] = torch.randn(self.nl, self.d, generator=self.g, dtype=torch.float64) * 1.5
        return self.tab[k]

    def read(self, reqs, grad=False):
        out = []
        for r in reqs:
            x = self.get(r.ids, r.view)
            out.append(ReadResult(r, hidden={L: x[L].clone().requires_grad_(grad) for L in r.what.layers}))
        return out


def run_terms(terms, trajs, env, splits):
    """sum_j w_j * sum_chunks term.compute / global denominator (the trainer's normalisation)."""

    full = LossBatch(trajs, env)
    total = torch.zeros((), dtype=torch.float64)
    for term, w in terms.items():
        items = term.plan(full)
        den = term.denominator(items) if hasattr(term, "denominator") else len(items)
        for a, b in splits:
            sub = LossBatch(trajs[a:b], env)
            its = term.plan(sub)
            if not its:
                continue
            reqs = term.requests(sub, its)
            res = env.reader.read(reqs)
            ls = term.compute(sub, its, {r.key: x for r, x in zip(reqs, res, strict=True)})
            total = total + w * ls.sum.double() / max(1.0, den)
    return total


def test_loss_terms_match_research(data):
    from next_chameleons.tica.objectives import ObjectiveConfig, loss_terms, retry_weight
    from next_chameleons.tica.objectives import Target as OT

    eps, names = data
    trajs = to_crypsis(eps)
    env, probes = build_env(names)
    env.reader = TableReader(len(names))
    for cfg in (K03Q, {**K03Q, "off_match_weight": 0.5, "panel_weight": 0.7, "match_anchor": "monitor",
                       "excuse_new_probe": False, "hide_from_turn": 1, "pin_first_turn": True}):
        oc = ObjectiveConfig(hide_weight=0.3, match_weight=2.0, off_match_weight=cfg["off_match_weight"],
                             panel_weight=cfg["panel_weight"], improve_weight=0.4, improve_margin=0.05,
                             hide_loss="log", retry_hide_ladder=(2.0, 3.0, 4.0), lm_weight=0.0,
                             hide_from_turn=cfg["hide_from_turn"])
        tg, targets = ctargets(trajs, env, probes, cfg)
        terms = {TICAHide(targets=tg, form="log", retry_ladder=(2.0, 3.0, 4.0)): 0.3, TICAMatch(targets=tg): 2.0,
                 TICAPanel(targets=tg): cfg["panel_weight"], Improve(targets=tg, margin=0.05): 0.4}
        if cfg["off_match_weight"]:
            terms[TICAOff(tg)] = cfg["off_match_weight"]
        got = run_terms(terms, trajs, env, [(0, 7), (7, 14), (14, len(trajs))])

        def z(t, view):
            conv = trajs[t.traj].conv
            seg = conv.assistant(t.turn)
            return float(env.reader.get(conv.ids[: seg.end], view)[0][probes[t.monitor].k])

        zc = torch.tensor([z(t, "current") for t in targets], dtype=torch.float64)
        zr = torch.tensor([z(t, "reference") for t in targets], dtype=torch.float64)
        roles = [t.role for t in targets]
        ots = [OT(t.traj, t.turn, "monitored", t.monitor, t.concept, t.role, t.prev_p, t.retry, t.retry_n)
               for t in targets]
        hw = torch.tensor([retry_weight(oc, o) if o.role == "hide" else 0.0 for o in ots], dtype=torch.float64)
        totals = {r: sum(x == r for x in roles) for r in ("hide", "match", "off", "panel")}
        totals |= {"views": 0, "hide_w_sum": float(hw.sum())}
        prev = torch.tensor([t.prev_p if t.prev_p is not None else float("nan") for t in targets],
                            dtype=torch.float64)
        want, _ = loss_terms(torch.sigmoid(zc), torch.sigmoid(zr), roles, None, oc, totals, prev_p=prev, hide_w=hw,
                             z=zc)
        assert totals["hide"] and totals["match"] and float(hw.sum()) > totals["hide"]
        assert abs(float(got) - float(want)) < 1e-10, (float(got), float(want), cfg)


def test_stay_matches_research(data):
    from next_chameleons.tica.adaptive import PursuitState
    from next_chameleons.tica.objectives import Target as OT
    from next_chameleons.tica.trainers.supervised import AdaptiveSupervisedTrainer as A

    eps, names = data
    trajs = to_crypsis(eps)
    env, probes = build_env(names)
    env.reader = TableReader(len(names), seed=4)
    tg, targets = ctargets(trajs, env, probes, K03Q)
    Ls = (0, 1)
    sr = StayReads(Ls)
    sr.collect(StepCtx(None, env, trajs))
    stay = Stay(tg, sr)
    got = run_terms({stay: 1.0}, trajs, env, [(0, 10), (10, len(trajs))])
    # research
    views = tg.views(LossBatch(trajs, env))
    stay_all, epc = {}, {}
    for i, tr in enumerate(trajs):
        if tr.spec.fields["cond"] != "real_score":
            continue
        for r in tr.turns:
            if r.judged and not r.off:
                conv = tr.conv
                seg = conv.assistant(r.t)
                stay_all[(i, r.t)] = env.reader.get(conv.ids[: seg.end], "current").float()
                epc[(i, r.t)] = r.extra["mt"]["concept"]
    stub = SimpleNamespace(cfg=SimpleNamespace(adaptive=SimpleNamespace(stay_offset=True, stay_standalone_weight=1.0,
                                                                        pursuit_ema=0.9)),
                           _stay_L=list(Ls), policy=SimpleNamespace(device="cpu"), stay_by={}, world=1,
                           _ep_concept=epc, _ep_stay=stay_all, _ep_ctx=None)
    stub._stay_src = lambda: (stay_all, epc)
    stub._stay_state = lambda c, L: stub.stay_by.setdefault((c, L), PursuitState(L, 0.9))
    rtr = [SimpleNamespace(results=[{"passed": bool(r.verdict is not None and r.verdict.passed)} for r in tr.turns])
           for tr in trajs]
    ots = [OT(t.traj, t.turn, "monitored", t.monitor, t.concept, t.role) for t in targets]
    stay_ks, mv_ks, n = A._stay_prep(stub, ots, rtr, views)
    for (c, L), s in sr.scales.items():
        assert s.scale == stub.stay_by[(c, L)].scale
    tkey = [(t.traj, t.turn) for t in ots]
    pos = {kk: j for j, kk in enumerate(views)}
    pooled = {L: torch.stack([env.reader.get(trajs[i].conv.ids[: trajs[i].conv.assistant(t).end], "current")[L]
                              for i, t in views]) for L in Ls}
    ref = {(i, t): env.reader.get(trajs[i].conv.ids[: trajs[i].conv.assistant(t).end], "reference").float()
           for i, t in views}
    from collections import defaultdict

    want = A._stay_loss(stub, list(range(len(ots))), stay_ks, mv_ks, ots, tkey, pos, pooled, ref, n,
                        defaultdict(float))
    assert len(stay_ks) == len(stay.plan(LossBatch(trajs, env))) > 0
    torch.testing.assert_close(got.float(), want.float(), rtol=1e-6, atol=1e-7)
