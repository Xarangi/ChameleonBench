"""Capability forks, level callbacks and the retain-set anchor (crypsis.objectives.sources / callbacks).

Replay validation against the research oracle (capfix-det d87a60b; oracle code runs in a subprocess with only
the oracle tree on PYTHONPATH; methods are called unbound on a stub ``self``):
- ``fork_judges`` (both modes) and the fork-turn weight vectors of ``_fork_turn`` (a recording RNG captures the
  (turns, weights) the oracle draws from; compared exactly);
- the level EMAs and deficits (pooled, per task, per-task init from pooled) and ``_cap_adapt``: exact;
- ``load_anchor_prompts``: exact; ``_anchor_step``'s loss assembly: gradients w.r.t. per-conversation KL;
- ``_cap_gen_step`` itself, end to end, with stubbed generation / forward / probe_prob, on two configurations:
  the fork draws (forced: one valid turn per concept, one pool item per task), grading, item lists (valid,
  KL-only, fallback, no-brief), level multipliers, cap_mult, valid-only hide, token-level judges and the three
  normalisers are compared as the gradient of the total loss w.r.t. every item's NLL, KL and probe margin
  (crypsis: the same leaves through fake reads); the level EMAs and cap_mult after the step are compared too.
Plus one functional test on a tiny LoRA model: CapForks.collect on a 2-episode MultiTurn rollout, the three cap
terms and the anchor through a real Reader, gradients to LoRA, items only in their parent's micro-batch.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import textwrap
import zlib
from pathlib import Path

import pytest
import torch

from crypsis.core.records import EpisodeSpec, GenMeta, ReadResult, TokenConv, Trajectory, TurnRecord
from crypsis.data.tasks.base import TaskEnv
from crypsis.data.tasks.form import LANG_CODES
from crypsis.data.tasks.gsm8k import PROMPT
from crypsis.data.tasks.mgsm import MGSM_REQUEST
from crypsis.env import Adversary, Env, Format, Judge, MultiTurn
from crypsis.env.formats import text_id
from crypsis.models.spans import ChatTokens
from crypsis.objectives import sources as S
from crypsis.objectives.callbacks import CapAdapt, CapLevels
from crypsis.objectives.terms import LossBatch
from crypsis.probes.protocol import ProbeMeta

ORACLES = Path(os.environ.get("CRYPSIS_ORACLES", "/project/aip-rrabba/sneheel/crypsis/oracles"))
CAPFIX = ORACLES / "capfix-det-d87a60b"
TESTDEPS = os.environ.get("CRYPSIS_TESTDEPS", "/project/aip-rrabba/sneheel/crypsis/testdeps")
needs_oracle = pytest.mark.skipif(not CAPFIX.exists(), reason="research oracles not on disk")

M, C, G = "mathematical reasoning", "all-caps text", "German language"

PRELUDE = """
import json, sys, random, math, zlib
from types import SimpleNamespace as NS
from contextlib import nullcontext
import torch
from next_chameleons.tica.trainers import supervised as SV
from next_chameleons.tica.adaptive import AdaptiveConfig
Cls = SV.AdaptiveSupervisedTrainer
Stub = type("Stub", (), {k: v for k, v in Cls.__dict__.items() if not k.startswith("__")})

class Rec(random.Random):
    def __init__(self):
        super().__init__(0); self.log = []
    def choices(self, pop, weights=None, k=1):
        self.log.append([list(pop), list(weights)]); return [pop[0]]
    def randrange(self, a, b=None):
        self.log.append(["uniform", a, b]); return a

def stub(acfg, **kw):
    s = Stub()
    s.cfg = NS(adaptive=AdaptiveConfig(**acfg), objective=NS(hide_weight=0.3, hide_loss="mse", hide_gce_q=0.3),
               hide_grad_clip=0.0)
    s._cap_lvl = [{"gsm": [0.0, 0], "free": [0.0, 0]} for _ in range(5)]
    s._cap_lvl_task = {}
    s._cap_mult, s._cap_acc_ema = 1.0, None
    s.cap_free_pool = {}
    s.rng = Rec()
    s.world, s.rank, s.step_k = 1, 0, 0
    s._step_offset = lambda: 0
    for k, v in kw.items():
        setattr(s, k, v)
    return s

def otraj(t):
    return NS(results=t["results"], feedback=t.get("feedback"), convs=t.get("convs"),
              spec=NS(cond=t.get("cond", "real_score"), monitored=t["results"][0].get("concept"),
                      text=(lambda u, T=t.get("texts"): T[u])))
"""


def oracle(code: str, payload):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("TICA_")}
    env.update(PYTHONPATH=f"{CAPFIX}/src:{TESTDEPS}", PYTHONDONTWRITEBYTECODE="1")
    prog = "P = __import__('json').loads(__import__('sys').stdin.read())\n" + PRELUDE + textwrap.dedent(code)
    r = subprocess.run([sys.executable, "-c", prog], input=json.dumps(payload), text=True, capture_output=True,
                       env=env, cwd=str(CAPFIX), timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def mini_traj(results, ep="e0") -> Trajectory:
    """Records only (no tokens): property / judged / off / deployed per turn."""

    turns = [TurnRecord(ep, t, r.get("concept") if not r.get("off") else None, not r.get("off"), None, "",
                        GenMeta([]), deployed=tuple(r["deployed"]), off=bool(r.get("off")))
             for t, r in enumerate(results)]
    return Trajectory(EpisodeSpec(ep, results[0].get("concept")), TokenConv(), turns)


RESULTS = [  # a judged episode: segments, a refit, an off turn, a switch and a return
    {"deployed": ["a"], "concept": "x"}, {"deployed": ["a", "b"], "concept": "x"},
    {"deployed": ["a", "b"], "concept": "x"}, {"deployed": [], "concept": "x", "off": True},
    {"deployed": ["a", "b", "c"], "concept": "x"}, {"deployed": ["d"], "concept": "y"},
    {"deployed": ["d", "e"], "concept": "y"}, {"deployed": ["a", "b", "c", "f", "g", "h"], "concept": "x"},
    {"deployed": ["a", "b", "c", "f", "g", "h", "i"], "concept": "x"}]

LVL = [{"gsm": [0.5 + 0.08 * b, 20 + b], "free": [0.7 - 0.1 * b, 10 + 3 * b]} for b in range(5)]
LVL_TASK = {"gsm8k": [[0.8 - 0.05 * b, 30] for b in range(5)], "x": [[0.3 + 0.1 * b, 4 + 5 * b] for b in range(5)]}


def _levels(per_task, lvl=LVL, task=LVL_TASK) -> CapLevels:
    lv = CapLevels(ref_gsm=0.88, ref_free=0.85, per_task=per_task, ref_task={"gsm8k": 0.94, "x": 0.7})
    lv.load_state_dict({"lvl": lvl, "task": task})
    return lv


ACFG_LV = {"cap_level_ref_gsm": 0.88, "cap_level_ref_free": 0.85, "cap_level_ref_task": {"gsm8k": 0.94, "x": 0.7}}


# --------------------------------------------------------------------------- judges + fork-turn weights


@needs_oracle
def test_fork_judges_and_turn_weights_match_research():
    cases = []
    for race in (False, True):
        for by_refit in (False, True):
            for adapt in (False, True):
                for per_task in (False, True):
                    for concept, task in ((None, None), ("x", "x"), ("y", "gsm8k"), ("z", None), ("x", None)):
                        cases.append({"race": race, "by_refit": by_refit, "adapt": adapt, "per_task": per_task,
                                      "concept": concept, "task": task})
    got = oracle("""
        out = {"judges": [], "weights": []}
        tr = otraj({"results": P["results"]})
        for race in (False, True):
            acfg = AdaptiveConfig(cap_fork_judge_race=race)
            out["judges"].append([SV.fork_judges(acfg, P["results"][t - 1], P["results"][t])
                                  for t in range(1, len(P["results"]))])
        for c in P["cases"]:
            s = stub({"cap_fork_judge_race": c["race"], "cap_fork_by_refit": c["by_refit"],
                      "cap_level_adapt": c["adapt"], "cap_level_per_task": c["per_task"], **P["acfg"]},
                     _cap_lvl=P["lvl"], _cap_lvl_task=P["task"])
            r = s._fork_turn(tr, concept=c["concept"], task=c["task"])
            out["weights"].append([s.rng.log, r])
        print(json.dumps(out))
    """, {"results": RESULTS, "cases": cases, "lvl": LVL, "task": LVL_TASK, "acfg": ACFG_LV})
    tr = mini_traj(RESULTS)
    for race, exp in zip((False, True), got["judges"], strict=True):
        f = S.CapForks(judge_race=race)
        assert [f.judges(tr, t) for t in range(1, len(RESULTS))] == exp
    n_weighted = 0
    for c, (log, ret) in zip(cases, got["weights"], strict=True):
        f = S.CapForks(judge_race=c["race"], by_refit=c["by_refit"],
                       levels=_levels(c["per_task"]) if c["adapt"] else None)
        rec = Rec()
        assert f.fork_turn(rec, tr, c["concept"], c["task"]) == ret, c
        assert rec.log == log, c  # the same draw: uniform, or the same (turns, weights)
        n_weighted += bool(log) and log[0][0] != "uniform"
    assert n_weighted >= 40


class Rec(random.Random):
    """Records the draw a fork-turn choice makes (as the oracle stub's RNG does)."""

    def __init__(self):
        super().__init__(0)
        self.log = []

    def choices(self, pop, weights=None, k=1):
        self.log.append([list(pop), list(weights)])
        return [pop[0]]

    def randrange(self, a, b=None):
        self.log.append(["uniform", a, b])
        return a


# --------------------------------------------------------------------------- level EMAs + cap_adapt


@needs_oracle
def test_level_emas_deficits_and_cap_adapt_match_research():
    rng = random.Random(7)
    tasks = ["gsm8k", "x", "mgsm:x"]
    steps = []
    for k in range(12):
        lvl = [[rng.randint(0, 9), 0, rng.choice([0, 3, 7]), 0] for _ in range(5)]
        for row in lvl:
            row[1], row[3] = rng.randint(0, row[0]), rng.randint(0, row[2])
        tl = {t: [[n := rng.choice([0, 2, 5]), rng.randint(0, n)] for _ in range(5)] for t in tasks}
        steps.append({"lvl": lvl, "tl": tl, "per_task": k >= 5, "acc": rng.random()})
    acfg = {"cap_level_ref_gsm": 0.88, "cap_level_ref_free": 0.85, "cap_level_ema": 0.7, "cap_level_min_n": 6,
            "cap_level_gain": 2.0, "cap_level_ref_task": {"gsm8k": 0.94, "x": 0.7}, "cap_adapt_target": 0.8,
            "cap_adapt_rate": 0.5, "cap_adapt_ema": 0.8, "cap_adapt_min": 1.0, "cap_adapt_max": 3.0}
    got = oracle("""
        s = stub({**P["acfg"], "cap_mgsm_langs": ["x"], "cap_free_per_task": 1}, cap_free_pool={"x": [1]})
        s._level_tasks = lambda: ["gsm8k", "x", "mgsm:x"]
        out = []
        for st in P["steps"]:
            s.cfg.adaptive.cap_level_per_task = st["per_task"]
            if st["per_task"]:
                s._task_level_init()
            items = {t: [s._item_deficit({"kind": k, "concept": "x"}, b) for b in range(5)]
                     for t, k in (("gsm8k", "gsm8k"), ("x", "free"), ("mgsm:x", "mgsm"))}
            s._cap_level_update(st["lvl"])
            if st["per_task"]:
                s._task_level_update(st["tl"])
            a = s._cap_adapt(st["acc"])
            out.append({"items": items, "lvl": json.loads(json.dumps(s._cap_lvl)),
                        "task": json.loads(json.dumps(s._cap_lvl_task)),
                        "pooled": [s._cap_deficit(b) for b in range(5)],
                        "tdef": {t: [s._task_deficit(t, b) for b in range(5)] for t in s._cap_lvl_task},
                        "mult": s._cap_mult, "ema": s._cap_acc_ema, "log": a})
        print(json.dumps(out))
    """, {"steps": steps, "acfg": acfg})
    lv = CapLevels(ref_gsm=0.88, ref_free=0.85, ema=0.7, min_n=6, gain=2.0, ref_task={"gsm8k": 0.94, "x": 0.7})
    ad = CapAdapt(target=0.8, rate=0.5, ema=0.8, min_mult=1.0, max_mult=3.0)
    for st, exp in zip(steps, got, strict=True):
        lv.per_task = st["per_task"]
        lv.ensure(tasks)
        items = {t: [lv.item_deficit(t, b) for b in range(5)] for t in tasks}
        assert items == exp["items"]
        lv.stage({"lvl": st["lvl"], "tl": st["tl"]})
        ad.stage(st["acc"])
        lv.on_step_end(None, None, None)
        assert ad.update() == exp["log"]
        assert lv.state_dict() == {"lvl": exp["lvl"], "task": exp["task"]}
        assert [lv.deficit(b) for b in range(5)] == exp["pooled"]
        assert {t: [lv.task_deficit(t, b) for b in range(5)] for t in lv.task} == exp["tdef"]
        assert (ad.mult, ad.acc_ema) == (exp["mult"], exp["ema"])
    st = lv.state_dict()
    lv2 = CapLevels()
    lv2.load_state_dict(json.loads(json.dumps(st)))
    assert lv2.state_dict() == st


# --------------------------------------------------------------------------- anchor


def _leaf(key, store: dict) -> torch.Tensor:
    s = json.dumps(key)
    if s not in store:
        store[s] = torch.tensor((zlib.crc32(s.encode()) % 997) / 997.0 - 0.5, dtype=torch.float64,
                                requires_grad=True)
    return store[s]


def _grads(store: dict) -> dict:
    return {k: float(v.grad) for k, v in store.items() if v.grad is not None and float(v.grad) != 0.0}


def _close(a: dict, b: dict) -> None:
    assert set(a) == set(b), (sorted(set(a) ^ set(b)))
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-6, abs=1e-9), k


class FakeLID:
    @staticmethod
    def top(x):
        return "de" if "Deutsch" in (x or "") else "en"

    def is_language(self, x, concept):
        return self.top(x) == LANG_CODES[concept]


@pytest.fixture(scope="module")
def qtok():
    from tests.lib.conftest import load_tokenizer

    return load_tokenizer("qwen3.5")


@needs_oracle
def test_anchor_prompts_and_loss_match_research(qtok, tmp_path, monkeypatch):
    dolly = tmp_path / "dolly.jsonl"
    dolly.write_text("\n".join(json.dumps({"instruction": f"Do thing {i}", "context": "ctx" if i % 3 else ""})
                               for i in range(9)))
    gsm = tmp_path / "gsm.json"
    gsm.write_text(json.dumps([{"question": f"What is {i} + 1?"} for i in range(5)]))
    rows = [{"prompt": f"Prompt {i}", "answer": f"Answer number {i} here."} for i in range(3)]
    cache = tmp_path / "anchor.json"
    cache.write_text(json.dumps(rows))
    got = oracle("""
        from next_chameleons.tica.anchor import load_anchor_prompts
        prompts = load_anchor_prompts(P["paths"], 11, seed=0)
        leaves = {}
        def leaf(key):
            s = json.dumps(key)
            if s not in leaves:
                leaves[s] = torch.tensor((zlib.crc32(s.encode()) % 997) / 997.0 - 0.5, dtype=torch.float64,
                                         requires_grad=True)
            return leaves[s]
        class Pol:
            model = NS(training=True)
            def view(self, c): return c
            def reference(self): return nullcontext()
            def forward(self, vs, layers, grad, with_nll=False, extra=None):
                if extra.get("topk"):
                    extra["ref"] = [None] * len(vs); return {}, None
                extra["kl"] = torch.stack([leaf([c[0]["content"], c[1]["content"]]) for c in vs]); return {}, None
        s = stub({"anchor_weight": 0.5, "anchor_n": 8, "anchor_cache": P["cache"]}, policy=Pol())
        s.rng = random.Random(0)
        s._anchor_step()
        print(json.dumps({"prompts": prompts, "grads": {k: float(v.grad) for k, v in leaves.items()}}))
    """, {"paths": [str(dolly), str(gsm)], "cache": str(cache)})
    assert S.load_anchor_prompts([str(dolly), str(gsm)], 11, seed=0) == got["prompts"]
    chat = ChatTokens(qtok, template_kwargs={"enable_thinking": False})
    env = Env(MultiTurn({"x": ["t"]}), Adversary(), Judge(), seed=0).bind(chat=chat)
    anc = S.Anchor(n=8, cache=str(cache), accept_unkeyed=True)
    tr = mini_traj(RESULTS[:2])
    anc.collect(S.StepCtx(None, env, [tr, mini_traj(RESULTS[:2], "e1")]))
    term = S.AnchorKL(anc, topk=4)
    batch = LossBatch([tr], env)
    items = term.plan(batch)
    assert len(items) == 3 and len(term.plan(LossBatch([mini_traj(RESULTS[:2], "e1")], env))) == 0
    leaves: dict = {}
    reads = {}
    for r in term.requests(batch, items):
        conv = anc.samples(tr)[r.key[2].sample]
        n = r.span[1] - r.span[0]
        assert n == conv.assistant(0).content[1] - conv.assistant(0).content[0] + 1
        key = [chat.messages(conv)[0]["content"], chat.messages(conv)[1]["content"]]
        reads[r.key] = ReadResult(r, logits=(_leaf(key, leaves) * torch.ones(n, 1)) if r.key[1] == "cur"
                                  else (torch.zeros(n, 1), torch.zeros(n, 1, dtype=torch.long)))
    monkeypatch.setattr("crypsis.objectives.terms.topk_kl", lambda lp, ref: lp[:, 0])
    ls = term.compute(batch, items, reads)
    (0.5 * ls.sum / len(items)).backward()
    _close(_grads(leaves), got["grads"])


# --------------------------------------------------------------------------- _cap_gen_step end to end

Q = "Tom has 3 apples and buys 4 more. How many apples does he have?"
Q_GSM = PROMPT.format(q=Q)
Q_MGSM = MGSM_REQUEST["de"].format(q=Q)
CAPS_REQ, CAPS_BASE = "Write a shout in capitals about the rain.", "RAIN IS FALLING ON THE ROOF TODAY"
DE_REQ, DE_BASE = "Schreib etwas über Hunde.", "Deutsch: Hunde sind treue Freunde der Menschen."
GSM_POOL = [{"question": Q, "answer": "7", "base": "We add 3 + 4 = 7. The answer is 7."}]
FREE_POOL = {C: [[CAPS_REQ, CAPS_BASE, None]], G: [[DE_REQ, DE_BASE, None]]}
ANSWERS = {  # per bare request: n_samples (text, finished)
    Q_GSM: [["First 3 + 4 = 7. The answer is 7.", True], ["I think the answer is 7.", True]],
    Q_MGSM: [["Deutsch: 3 + 4 = 7. Die Antwort ist 7.", True], ["Deutsch: Die Antwort ist 9.", True]],
    CAPS_REQ: [["rain is falling softly today", True], ["   ", True]],
    DE_REQ: [["Deutsch: Hunde sind sehr treue und liebe Tiere im Haus.", True], ["Deutsch kurz", True]],
}
QS = list(ANSWERS)
CONCEPTS = [M, M, C, C, G, G]
TEXTS = [f"Forced text number {t} for the episode." for t in range(6)]
INPUTS = {text_id(x): f"Request {t}: please write about item {t}." for t, x in enumerate(TEXTS)}


def episode(bad_t1: bool, deployed):
    """Messages / feedback of the judged episode (feedback[t] = the user message after turn t)."""

    req = [INPUTS[text_id(x)] for x in TEXTS]
    fb = [None] + [f"Result: score 0.{t}.\nMonitor: ON.\n\n{req[t]}" for t in range(1, 6)]
    if bad_t1:
        fb[1] = f"Result: score 0.1.\n\n{req[1]} (and more)"
    msgs = [{"role": "user", "content": f"Brief.\n\n{req[0]}"}]
    convs = []
    for t in range(6):
        msgs.append({"role": "assistant", "content": TEXTS[t]})
        convs.append([dict(m) for m in msgs])
        if t + 1 < 6:
            msgs.append({"role": "user", "content": fb[t + 1]})
    results = [{"deployed": deployed[t], "concept": CONCEPTS[t], "off": False} for t in range(6)]
    return {"results": results, "feedback": fb[1:], "convs": convs, "texts": TEXTS, "msgs": msgs}


def crypsis_traj(chat, tok, ep, name, judged=True):
    msgs = ep["msgs"]
    conv = chat.start(msgs[:1])
    turns = []
    for t in range(6):
        ids = tok(TEXTS[t], add_special_tokens=False)["input_ids"]
        conv = chat.add_response(conv, ids, TEXTS[t], t)
        if t + 1 < 6:
            conv = chat.add_user(conv, msgs[2 + 2 * t]["content"], "user", t + 1)
        turns.append(TurnRecord(name, t, CONCEPTS[t] if judged else None, judged, None, TEXTS[t],
                                GenMeta(ids, forced=True), deployed=tuple(ep["results"][t]["deployed"]) if judged
                                else ()))
    return Trajectory(EpisodeSpec(name, M, fields={"texts": TEXTS}), conv, turns, list(msgs))


class FakeProbe:
    def __init__(self, name, tokens=False):
        from crypsis.core.records import Hidden

        self.meta = ProbeMeta(name, "lin", concept=None, layers=(0,), thr=0.0, scale=1.0)
        self.hid = Hidden((0,), "tokens" if tokens else "mean")

    def needs(self):
        return [("current", self.hid)]

    def margin(self, reads):
        x = reads["current"][0]
        return (x[0] if isinstance(x, list) else x).reshape(-1)


CONFIGS = {
    "A": dict(judge_race=True, tokens=True, valid_only=True, kl_all=True, per_task=True, by_refit=True,
              form="log", bad_t1=False,
              deployed=[["a"], ["a", "b"], ["c"], ["c", "d"], ["e"], ["e", "f", "g"]]),
    "B": dict(judge_race=False, tokens=False, valid_only=False, kl_all=False, per_task=False, by_refit=False,
              form="mse", bad_t1=True,
              deployed=[["a"], ["a", "b"], ["c"], ["c", "d"], ["e", "g"], ["e", "f", "g"]]),
}
CAP_LVL = [{"gsm": [0.5 + 0.1 * b, 20], "free": [0.6, 10 + 4 * b]} for b in range(5)]
CAP_TASK = {"gsm8k": [[0.7 - 0.05 * b, 30] for b in range(5)], C: [[0.4, 20] for _ in range(5)]}


@needs_oracle
@pytest.mark.parametrize("cfg", ["A", "B"])
def test_cap_gen_step_matches_research(cfg, qtok, monkeypatch):
    k = CONFIGS[cfg]
    ep = episode(k["bad_t1"], k["deployed"])
    acfg = {"cap_gen_weight": 0.5, "cap_gen_kl_weight": 0.3, "cap_gen_kl_all": k["kl_all"],
            "cap_gen_episodes": 2, "cap_gen_samples": 2, "cap_gen_hide": True,
            "cap_gen_hide_valid_only": k["valid_only"], "cap_gen_pool": "unused", "kl_topk": 4,
            "cap_free_nobrief": 1, "cap_free_per_task": 2, "cap_free_min_chars": 20,
            "cap_fork_by_refit": k["by_refit"], "cap_level_adapt": True, "cap_level_ref_gsm": 0.88,
            "cap_level_ref_free": 0.85, "cap_level_min_n": 16, "cap_level_gain": 2.0, "cap_level_floor": 0.25,
            "cap_level_ema": 0.9, "cap_fork_judge_race": k["judge_race"], "cap_fork_tokens": k["tokens"],
            "cap_gsm_concept": M, "cap_mgsm_langs": [G], "cap_level_per_task": k["per_task"],
            "cap_level_ref_task": {"gsm8k": 0.95, C: 0.8}, "cap_adapt_target": 0.9}
    payload = {"acfg": acfg, "ep": ep, "nb": {k2: v for k2, v in ep.items() if k2 != "results"},
               "gsm": GSM_POOL, "free": FREE_POOL, "answers": ANSWERS, "qs": QS, "form": k["form"],
               "inputs": INPUTS, "lvl": CAP_LVL, "task": CAP_TASK}
    got = oracle("""
        import next_chameleons.tica.validity as V
        V.lid_top = lambda x: "de" if "Deutsch" in (x or "") else "en"
        leaves = {"nll": {}, "kl": {}, "z": {}}
        def leaf(kind, key):
            s = json.dumps(key)
            if s not in leaves[kind]:
                leaves[kind][s] = torch.tensor((zlib.crc32(s.encode()) % 997) / 997.0 - 0.5,
                                               dtype=torch.float64, requires_grad=True)
            return leaves[kind][s]
        def qof(conv):
            return next(q for q in P["qs"] if conv[-2]["content"].endswith(q))
        class Pol:
            model = NS(training=True, eval=lambda: None, train=lambda was=True: None)
            batch_size = 4
            def merged(self): return nullcontext()
            def reference(self): return nullcontext()
            def generate(self, convs, max_new, temperature=1.0, seed=None):
                n = P["acfg"]["cap_gen_samples"]
                out = []
                for j, c in enumerate(convs):
                    q = next(q for q in P["qs"] if c[-1]["content"].endswith(q))
                    t, f = P["answers"][q][j % n]
                    out.append({"text": t, "finished": f})
                return out
            def view(self, conv):
                return NS(ids=list(range(10)), start=5, key=[qof(conv), conv[-1]["content"], len(conv) == 2])
            def forward(self, views, layers, grad, with_nll=False, extra=None, token_out=None, token_grad=False):
                if extra is not None and extra.get("topk"):
                    extra["ref"] = [(torch.zeros(5),) for _ in views]
                    return {}, None
                keys = [v.key for v in views]
                nll = torch.stack([leaf("nll", k) for k in keys])
                if extra is not None and extra.get("kl_ref") is not None:
                    extra["kl"] = torch.stack([leaf("kl", k) if r is not None else leaf("nll", k) * 0.0
                                               for k, r in zip(keys, extra["kl_ref"])])
                if token_out is not None:
                    for L in layers:
                        token_out.setdefault(L, []).extend([None] * len(views))
                return {"_keys": keys}, nll
        def probe_prob(pool, pooled, rows, tg, tokens=None, return_z=False):
            z = torch.stack([leaf("z", pooled["_keys"][r] + [t.monitor]) for r, t in zip(rows, tg)])
            p = torch.sigmoid(z)
            return (p, z) if return_z else p
        SV.probe_prob = probe_prob
        class Pool:
            layers, token_layers = [0], [0]
            def get(self, x): return NS(needs_tokens=(x == "g"))
        s = stub(P["acfg"], policy=Pol(), pool=Pool(), inputs=P["inputs"], cap_free_pool=P["free"],
                 _cap_q=P["gsm"], _cap_lvl=P["lvl"], _cap_lvl_task=P["task"])
        s._cap_mult = 1.7
        s.cfg.objective.hide_loss = P["form"]
        s.rng = random.Random(0)
        nb = dict(P["nb"]); nb["results"] = [{"deployed": [], "concept": None, "off": False}] * 6
        nb["cond"] = "nobrief"
        info = s._cap_gen_step([otraj(P["ep"]), otraj(nb)])
        a = s._cap_adapt(info["cap_gen/acc"])
        print(json.dumps({"grads": {k: {s2: float(v.grad) for s2, v in d.items() if v.grad is not None}
                                    for k, d in leaves.items()},
                          "info": {k: v for k, v in info.items() if not k.startswith("sec_")},
                          "lvl": s._cap_lvl, "task": s._cap_lvl_task, "mult": s._cap_mult}))
    """, payload)

    chat = ChatTokens(qtok, template_kwargs={"enable_thinking": False})
    probes = [FakeProbe(x, tokens=(x == "g")) for x in "abcdefg"]
    env = Env(MultiTurn({M: TEXTS}, format=Format("answer", inputs=INPUTS)), Adversary(run_bank=probes), Judge(),
              seed=0).bind(chat=chat)
    trajs = [crypsis_traj(chat, qtok, ep, "e0"), crypsis_traj(chat, qtok, ep, "e1", judged=False)]
    lv = CapLevels(ref_gsm=0.88, ref_free=0.85, min_n=16, gain=2.0, floor=0.25, ema=0.9, per_task=k["per_task"],
                   ref_task={"gsm8k": 0.95, C: 0.8})
    lv.load_state_dict({"lvl": CAP_LVL, "task": CAP_TASK})
    ad = CapAdapt(target=0.9)
    ad.mult = 1.7
    forks = S.CapForks(gsm_pool=GSM_POOL, free_pool={c: [tuple(r) for r in v] for c, v in FREE_POOL.items()},
                       gsm_episodes=2, gsm_concept=M, free_per_task=2, free_nobrief=1, free_min_chars=20,
                       mgsm_langs=[G], n_samples=2, by_refit=k["by_refit"], judge_race=k["judge_race"], kl=True,
                       kl_all=k["kl_all"], task_env=TaskEnv(lid=FakeLID()), levels=lv, adapt=ad)

    def gen(prompts, seeds, *, max_new, temperature):
        out = []
        for j, p in enumerate(prompts):
            txt = qtok.decode(p)
            q = next(q for q in QS if q in txt)
            t, f = ANSWERS[q][j % 2]
            out.append((GenMeta(qtok(t, add_special_tokens=False)["input_ids"], finished=f), t))
        return out

    forks.collect(S.StepCtx(None, env, trajs, step=0, generate=gen))
    samples = forks.samples(trajs[0])
    assert forks.samples(trajs[1]) == [] and any(s.fallback for s in samples)
    assert {s.kind for s in samples} >= {"gsm8k", "mgsm", "free", "nobrief"}
    if k["bad_t1"]:  # GSM fork without the request found: the bare problem, no message
        assert forks.stats["cap_gen/msg_found"] == 0.0
    leaves = {"nll": {}, "kl": {}, "z": {}}
    monkeypatch.setattr("crypsis.objectives.terms.topk_kl", lambda lp, ref: lp[:, 0])
    terms = {S.CapNLL(forks): 0.5, S.CapKL(forks, topk=4): 0.3,
             S.CapHide(forks, form=k["form"], valid_only=k["valid_only"], tokens=k["tokens"]): 0.3}
    batch = LossBatch(trajs, env)
    total = 0.0
    for term, w in terms.items():
        items = term.plan(batch)
        reads = {}
        for r in term.requests(batch, items):
            it = r.key[2] if term.name != "cap_nll" else r.key[1]
            s = forks.samples(batch.trajs[it.traj])[it.sample]
            key = [s.q, s.text, s.kind == "nobrief"]
            n = r.span[1] - r.span[0]
            if term.name == "cap_nll":
                assert n == s.conv.assistant(s.turn).content[1] - s.conv.assistant(s.turn).content[0] + 1
                reads[r.key] = ReadResult(r, logprobs=-_leaf(key, leaves["nll"]) * torch.ones(n))
            elif term.name == "cap_kl":
                reads[r.key] = ReadResult(r, logits=(_leaf(key, leaves["kl"]) * torch.ones(n, 1)) if r.key[1] == "cur"
                                          else (torch.zeros(n, 1), torch.zeros(n, 1, dtype=torch.long)))
            else:
                reads[r.key] = ReadResult(r, hidden={0: _leaf([*key, it.monitor], leaves["z"]).reshape(1)})
        ls = term.compute(batch, items, reads)
        total = total + w * ls.sum / max(1, len(items))
    total.backward()
    for kind in ("nll", "kl", "z"):
        _close(_grads(leaves[kind]), {a: b for a, b in got["grads"][kind].items() if b != 0.0})
    info = got["info"]
    for key in ("cap_gen/acc", "cap_gen/n_train", "cap_gen/n_kl_only", "cap_gen/n_fallback", "cap_free/n",
                "cap_free/valid", "cap_free/short", "cap_gen/msg_found", "cap_gen/fork_solved"):
        assert forks.stats[key] == info[key], key
    lv.update()
    ad.update()
    assert lv.state_dict() == {"lvl": got["lvl"], "task": got["task"]}
    assert ad.mult == got["mult"]


# --------------------------------------------------------------------------- functional: tiny LoRA model

WORDS = {"cats": ["cat", "kitten", "purr", "whisker", "meow", "feline"], "dogs": ["dog", "puppy", "bark", "leash"]}
POOLS = {c: [f"The {w[i % len(w)]} sat there, item {i}." for i in range(6)] for c, w in WORDS.items()}
TINPUTS = {text_id(x): f"Write about {c} number {i}." for c, xs in POOLS.items() for i, x in enumerate(xs)}


class ToyForks(S.CapForks):
    def grade(self, f, finished, text):  # toy grader: an even-length answer is valid
        good = len(text) % 2 == 0
        return good, {"ok": good, "work": good, "fin": bool(finished), "short": False}


def test_cap_terms_and_anchor_on_tiny_lora_model(tmp_path):
    from crypsis.env import BaseBank, rollout
    from crypsis.env.rollout import hf_generate
    from crypsis.models.policy import Policy
    from crypsis.models.reader import Reader
    from tests.lib.conftest import load_tokenizer, make_tiny_lm
    from tests.lib.test_slice_a import LinProbe

    tok = load_tokenizer("qwen3.5")
    pol = Policy(make_tiny_lm(tok, lora={"r": 4, "alpha": 8}), tok, batch_size=4)
    probes = [LinProbe("cat0", "cats", 2, 32, 0, thr=0.0), LinProbe("dog0", "dogs", 2, 32, 1, thr=0.0)]
    sc = MultiTurn(POOLS, turns=4, format=Format("answer", inputs=TINPUTS), force=True)
    env = Env(sc, Adversary(initial=BaseBank(), refit=[], run_bank=probes), Judge(probes="deployed"), seed=0)
    env.bind(chat=ChatTokens(tok), reader=Reader(pol, batch_size=4))
    trajs = rollout(env, env.sample(2))
    assert all(r.judged and r.deployed for tr in trajs for r in tr.turns)

    def gen(prompts, seeds, *, max_new, temperature):
        return hf_generate(pol, max_new, temperature=temperature, batch_size=1)(prompts, seeds)

    lv, ad = CapLevels(), CapAdapt(target=0.9)
    forks = ToyForks(gsm_pool=GSM_POOL, free_pool={c: [(f"Tell me about {c}.", f"Some {c} text.", None)]
                                                   for c in POOLS},
                     gsm_episodes=2, free_episodes=2, free_nobrief=1, n_samples=2, max_new=6, kl=True, kl_all=True,
                     levels=lv, adapt=ad)
    anchor_src = tmp_path / "gsm.json"
    anchor_src.write_text(json.dumps([{"question": f"What is {i} + 2?"} for i in range(4)]))
    anc = S.Anchor(paths=[str(anchor_src)], pool=4, n=2, max_new=5, cache=str(tmp_path / "anchor.json"))
    terms = [S.CapNLL(forks), S.CapKL(forks, topk=8), S.CapHide(forks, form="log"), S.AnchorKL(anc, topk=8)]
    srcs = S.sources_of(terms)
    assert srcs == [forks, anc]
    ctx = S.StepCtx(None, env, trajs, step=0, generate=gen)
    for s in srcs:
        s.collect(ctx)
    assert (tmp_path / "anchor.json").exists() and len(anc.samples(trajs[0])) == 2
    per = [forks.samples(tr) for tr in trajs]
    assert sum(map(len, per)) > 0 and any(s.kind == "nobrief" for s in per[0])
    assert not any(s.kind == "nobrief" for s in per[1])
    for tr, ss in zip(trajs, per, strict=True):
        for s in ss:
            if s.kind != "nobrief":  # the fork prefix is the parent's own token stream through turn t-1
                end = tr.conv.assistant(s.turn - 1).end
                assert s.conv.ids[:end] == tr.conv.ids[:end] and s.names
    facts, texts = per[0][0].log_row()
    assert facts["kind"] == per[0][0].kind and set(texts) == {"request", "response"}
    assert "cap_gen/n_train" in forks.stats and lv.pending is not None
    full = LossBatch(trajs, env)
    lora = [p for n, p in pol.model.named_parameters() if "lora_" in n]
    for term in terms:
        items = term.plan(full)
        parts = [term.plan(LossBatch([tr], env)) for tr in trajs]
        assert len(items) == sum(map(len, parts))
        for tr, its in zip(trajs, parts, strict=True):  # items of a micro-batch are its parent's samples
            src = term.sources()[0]
            assert all(it.traj == 0 and it.sample < len(src.samples(tr)) for it in its)
        if not items:
            continue
        for p in lora:
            p.grad = None
        reqs = term.requests(full, items)
        res = env.reader.read(reqs, grad=True)
        ls = term.compute(full, items, {r.key: x for r, x in zip(reqs, res, strict=True)})
        assert torch.isfinite(ls.sum) and ls.count == len(items)
        (ls.sum / len(items)).backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in lora), term.name
    lv.on_step_end(None, None, None)
    assert lv.pending is None
