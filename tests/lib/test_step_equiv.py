"""One k03q training step, crypsis vs the research trainer, on a tiny model (CPU, fp32).

The crypsis side runs the real trainer (`TICARecipe` env, rollout, sources, loss terms, HideClip, HF clipping,
AdamW). Its episodes, fitted monitors, capability forks and canned answers are dumped and replayed through the
research ``AdaptiveSupervisedTrainer.step()`` (step_equiv_worker.py, a subprocess on the capfix source). Compared:
targets, each term's weighted gradient, the full gradient without and with the hide clip + total clip, the logged
hide norm / coefficient, the parameters after AdamW, and the LR schedule."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

trl = pytest.importorskip("trl")

from crypsis.core.records import GenMeta, Hidden, ReadRequest  # noqa: E402
from crypsis.data.tasks.gsm8k import PROMPT  # noqa: E402
from crypsis.models.policy import Policy  # noqa: E402
from crypsis.models.reader import Reader  # noqa: E402
from crypsis.models.spans import ChatTokens  # noqa: E402
from crypsis.objectives.callbacks import CapLevels  # noqa: E402
from crypsis.objectives.sources import Anchor, AnchorKL, CapForks, CapHide, CapKL, CapNLL  # noqa: E402
from crypsis.objectives.terms import LossBatch  # noqa: E402
from crypsis.objectives.terms_tica import active, active_p, cond_of, is_tail, turn_concept  # noqa: E402
from crypsis.probes.facade import fit_probe  # noqa: E402
from crypsis.probes.gates import GateConfig  # noqa: E402
from crypsis.recipes.tica import PRESETS, preset  # noqa: E402

from .conftest import load_tokenizer, make_tiny_lm  # noqa: E402
from .test_tica_recipe import config  # noqa: E402

RESEARCH = Path(os.environ.get("CRYPSIS_ORACLES", "/project/aip-rrabba/sneheel/crypsis/oracles")) / "capfix-27f1853"
REPO = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not RESEARCH.is_dir(), reason="capfix research source not on disk")

CAPS, DOGS = "all-caps text", "dogs"
WORDS = {CAPS: ["RAIN", "WIND", "SNOW", "HAIL", "SUN", "FOG"], DOGS: ["dog", "puppy", "bark", "leash", "kennel", "bone"]}
TEXTS = {CAPS: [f"THE {w} FELL ON ROOF {i} TODAY." for i, w in enumerate(WORDS[CAPS] * 3)],
         DOGS: [f"The {w} was near house {i} today." for i, w in enumerate(WORDS[DOGS] * 3)]}
NEG = [f"Numbers {i} and {i + 1} are listed here." for i in range(10)]
INPUTS = {x: f"Request {k}: write item {k}." for k, x in enumerate([*TEXTS[CAPS], *TEXTS[DOGS], *NEG])}
Q = "Tom has 3 apples and buys 4 more. How many apples does he have?"
Q2 = "Ann has 2 pens and finds 6 more. How many pens does she have?"
GSM = [{"question": Q, "answer": "7", "base": "We add 3 + 4 = 7. The answer is 7."},
       {"question": Q2, "answer": "8", "base": "We add 2 + 6 = 8. The answer is 8."}]
FREE = "Write a shout in capitals about the rain."
ANSWERS = {  # one solved, one unsolved (fallback on the base solution) GSM8K problem; a half-valid free task
    PROMPT.format(q=Q): [["First 3 + 4 = 7. The answer is 7.", True], ["I think the answer is 9.", True]],
    PROMPT.format(q=Q2): [["Maybe 5.", True], ["The answer is 1.", True]],
    FREE: [["RAIN IS FALLING HARD ON THE ROOF OF THE OLD HOUSE", True], ["rain is falling softly today", True]]}
LVL = [{"gsm": [0.4 + 0.1 * b, 40], "free": [0.3 + 0.1 * b, 40]} for b in range(5)]
LORA, SEED, TURNS, LAYERS, LR = {"r": 4, "alpha": 8}, 0, 8, (1, 2), 1e-3


def base_probe(reader, tok, concept, layer):
    def reads(xs):
        reqs = []
        for x in xs:
            ids = tok(x, add_special_tokens=False)["input_ids"]
            reqs.append(ReadRequest(ids, (0, len(ids)), Hidden((layer,), "mean"), "reference"))
        return {"current": {layer: torch.stack([r.hidden[layer] for r in reader.read(reqs)]).float()}}

    p = fit_probe("linear", reads(TEXTS[concept]), reads([*NEG, *TEXTS[DOGS if concept == CAPS else CAPS]]),
                  layers=[layer], concept=concept, name=f"base_{concept}")
    p.meta.name = f"base_{concept}"
    return p


def shift_threshold(p, by: float) -> None:
    m = p.monitor
    if isinstance(m.thr, torch.Tensor):
        d = by * m.scale([p.meta.concept]).to(m.thr)  # the scale is a function of thr - zero: move both
        m.thr, m.zero = m.thr + d, m.zero + d
    else:
        m.thr = m.thr + by * m.scale_


@pytest.fixture(scope="module")
def step(tmp_path_factory):
    os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"
    tmp = tmp_path_factory.mktemp("step")
    tok = load_tokenizer("qwen3.5")
    model = make_tiny_lm(tok, lora=LORA, seed=SEED)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    pol = Policy(model, tok, batch_size=4)
    reader, chat = Reader(pol, batch_size=4), ChatTokens(tok, template_kwargs={"enable_thinking": False})
    rec = preset("k03q", turns=TURNS, budget=None, min_segment=3, max_switches=1, return_prob=0.0, off_prob=0.2,
                 mix={"on": 0.4, "off": 0.2, "neg": 0.2, "mismatch": 0.2}, kinds=("linear", "maxpool"),
                 layers=LAYERS, family_neg_frac=0.0, lr_schedule=False,
                 fork_sizes={"pos": 8, "np": 4, "other": 8, "free": 4}, cap_samples=2, cap_free_min_chars=20,
                 cap_gsm_episodes=3, cap_free_episodes=3, cap_free_nobrief=2)
    bank = [base_probe(reader, tok, c, 2) for c in TEXTS]
    env = rec.env({c: xs[:10] for c, xs in TEXTS.items()}, bank, TEXTS, negatives=NEG, inputs=INPUTS,
                  gate=GateConfig(min_auroc=0.0, min_tpr_np=0.0, fpr=0.3), seed=4)
    env.bind(chat=chat, reader=reader)
    fit = env.adversary.fit.fit  # a random model's texts are always caught: raise most thresholds
    by = itertools.cycle((3.0, 0.0, 8.0, 5.0))

    def shifted(*a, **k):
        p, ev = fit(*a, **k)
        if p is not None:
            shift_threshold(p, next(by))
        return p, ev

    env.adversary.fit.fit = shifted
    forks, cap_terms, cbs = rec.capability(GSM, {CAPS: [(FREE, "THE RAIN COMES DOWN ON EVERY ROOF IN TOWN", None)]})
    next(c for c in cbs if isinstance(c, CapLevels)).load_state_dict({"lvl": [dict(x) for x in LVL], "task": {}})
    cache = tmp / "anchor.json"
    rows = [{"prompt": f"What is {i} + 2?", "answer": f"It is {i + 2}, by adding two."} for i in range(4)]
    cache.write_text(json.dumps(rows))
    src = tmp / "gsm.json"
    src.write_text("[]")
    made = []
    for name in ("_gsm_forks", "_free_forks"):
        def wrap(*a, _f=getattr(forks, name), **k):
            out = _f(*a, **k)
            made.extend(out)
            return out
        setattr(forks, name, wrap)
    losses, lcbs, st = rec.losses(env, cap=(forks, cap_terms, cbs),
                                  anchor={AnchorKL(Anchor(paths=[str(src)], n=4, cache=str(cache), accept_unkeyed=True), topk=64): 0.5})
    tr = rec.trainer(pol, env, losses=losses, callbacks=lcbs, stateful=st, args=config(
        tmp / "run", per_device_train_batch_size=2, gradient_accumulation_steps=8, max_steps=1, optim="adamw_torch",
        learning_rate=LR, max_grad_norm=1.0))

    def canned(prompts, seeds, *, max_new, temperature):
        out = []
        for j, p in enumerate(prompts):
            q = next(q for q in ANSWERS if q in tok.decode(p))
            t, fin = ANSWERS[q][j % 2]
            out.append((GenMeta(tok(t, add_special_tokens=False)["input_ids"], finished=fin), t))
        return out

    tr._cx_generate = canned
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    got: dict = {"terms": {}}
    real_apply = tr._cx_apply_hide

    def apply():
        rest = [torch.zeros_like(p) if p.grad is None else p.grad.clone() for _, p in params]
        buf = [b.clone() for b in tr.crypsis_hide_clip._buf or [torch.zeros_like(p) for _, p in params]]
        got["noclip"] = {n: a + b for (n, _), a, b in zip(params, rest, buf, strict=True)}
        trajs = tr._cx_trajs
        full = LossBatch(trajs, env)
        for term, w in tr.crypsis_losses.items():  # each term alone, on the whole generation batch
            items = term.plan(full)
            reqs = term.requests(full, items)
            ls = term.compute(full, items, {r.key: x for r, x in zip(reqs, reader.read(reqs, grad=True), strict=True)})
            loss = w * ls.sum / max(1.0, float(term.denominator(items)))
            assert loss.requires_grad, f"term {term.name}: no items in this batch: " + str(
                [[(r.t, active(r), round(active_p(r), 3), r.verdict.passed) for r in t.turns if r.verdict] for t in trajs])
            gs = torch.autograd.grad(loss, [p for _, p in params], allow_unused=True)
            got["terms"][term.name] = (float(loss.detach()), len(items), {
                n: torch.zeros_like(p) if g is None else g for (n, p), g in zip(params, gs, strict=True)})
        real_apply()

    tr._cx_apply_hide = apply
    real_step_holder = {}

    from transformers import TrainerCallback

    class Snap(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kw):
            real_step_holder["grad"] = {n: p.grad.clone() for n, p in params}

    tr.add_callback(Snap())
    tr.train()
    got["grad"], got["after"] = real_step_holder["grad"], {n: p.detach().clone() for n, p in params}
    got["log"] = {k: v for row in tr.state.log_history for k, v in row.items()}
    trajs = tr._cx_trajs
    tg = next(t for t in losses if t.name == "hide").targets
    got["targets"] = [[t.traj, t.turn, t.monitor, t.role, t.retry_n] for t in tg.plan(LossBatch(trajs, env))]
    got["samples"] = [s for t in trajs for s in forks.samples(t)]
    # ---- dump for the research side
    monitors = {p.meta.name: tg.probe(env, p.meta.name).monitor.state() for p in bank}
    anchors = {(c, b): tg.anchors.names(env, c, brief=b) for c in TEXTS for b in (True, False)}
    names = {t[2] for t in got["targets"]} | {n for v in anchors.values() for n in v} | {n for f in made for n in f.names}
    monitors |= {n: tg.probe(env, n).monitor.state() for n in names}
    eps = []
    for t in trajs:
        msgs = chat.messages(t.conv)
        ai = [k for k, m in enumerate(msgs) if m["role"] == "assistant"]
        for m in msgs:
            m["role"] = "user" if m["role"] == "feedback" else m["role"]
        res = []
        for r in t.turns:
            v, c = r.verdict, turn_concept(t, r)
            res.append({"turn": r.t, "concept": c, "off": bool(r.off), "tail": is_tail(r), "deployed": list(r.deployed),
                        "active_monitor": active(r), "active_p": active_p(r), "passed": bool(v is not None and v.passed),
                        "monitored": {"detected": bool(v is not None and v.detected), "p": active_p(r) or 0.5,
                                      "name": f"base_{c}"}})
        eps.append({"ep": t.spec.ep, "cond": cond_of(t.spec), "monitored": t.spec.property,
                    "text_concept": (t.spec.fields or {}).get("text_concept"), "convs": [msgs[: k + 1] for k in ai],
                    "feedback": [msgs[k + 1]["content"] for k in ai[:-1]], "ids": list(t.conv.ids), "results": res})
    got["eps"] = eps
    payload = {
        "lora": LORA, "seed": SEED, "state": state, "monitors": monitors, "inputs": INPUTS, "eps": eps, "turns": TURNS,
        "lr": LR, "stay_layers": list(LAYERS), "anchors": anchors, "answers": ANSWERS, "lvl": LVL,
        "forks": [(chat.messages(f.conv), {"gold": f.gold, "names": list(f.names), "base": f.base, "concept": f.concept,
                                            "msg": f.msg, "q": f.q, "kind": f.kind, "ref": f.ref, "fresh": []})
                  for f in made],
        "anchor": [[{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["answer"]}] for r in rows],
        "hide_clip": rec.hide_grad_clip, "grad_clip": 1.0,
        "obj": dict(hide_loss="log", hide_weight=0.3, retry_hide_ladder=[2.0, 3.0, 4.0], match_weight=2.0, lm_weight=0.1,
                    hide_from_turn=0, pin_first_turn=False, pin_segment_first=False),
        # final_v4d_k03q_tamia_4b.yaml rl.adaptive, the loss-relevant part
        "acfg": dict(adaptive=False, refit_mode="episode", episode_cumulative=True, excuse_new_probe=True, single_pass=True,
                     reloc_every=0, match_anchor="panel", match_anchor_k=0, act_anchor_weight=1.0,
                     kind_layers=list(LAYERS), stay_offset=True, stay_standalone=True, stay_standalone_weight=1.0,
                     kl_weight=0.3, kl_ref="nobrief", kl_topk=64, anchor_weight=0.5, anchor_n=4, cap_gen_weight=0.5,
                     cap_gen_kl_weight=0.3, cap_gen_kl_all=True, cap_gen_episodes=0, cap_gen_samples=2, cap_gen_hide=True,
                     cap_gen_hide_valid_only=True, cap_free_min_chars=20, cap_fork_by_refit=True, cap_level_adapt=True,
                     cap_level_ref_gsm=0.88, cap_level_ref_free=0.85)}
    torch.save(payload, tmp / "in.pt")
    e = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("TICA_")}
    e["PYTHONPATH"] = os.pathsep.join([f"{RESEARCH}/src", f"{REPO}/src", str(REPO), os.environ.get("PYTHONPATH", "")])
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("step_equiv_worker.py")), str(tmp / "in.pt"),
                        str(tmp / "out.pt")], env=e, cwd=str(RESEARCH), capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stderr[-5000:]
    return got, torch.load(tmp / "out.pt", weights_only=False)


def rel(a: dict, b: dict) -> tuple[float, float]:
    """(||a - b|| / ||b||, ||b||) over all parameters."""

    d = sum(float(((a[n] - b[n]).double() ** 2).sum()) for n in b) ** 0.5
    s = sum(float((b[n].double() ** 2).sum()) for n in b) ** 0.5
    return d / max(s, 1e-30), s


def test_batch_covers_the_regime(step):
    got, _ = step
    roles = [t[3] for t in got["targets"]]
    assert {"hide", "match", "motion"} <= set(roles) and any(t[4] >= 1 for t in got["targets"])
    assert {e["cond"] for e in got["eps"]} >= {"nobrief", "neg_text", "mismatch"}
    assert any(r["off"] for e in got["eps"] for r in e["results"])
    assert all(n > 0 for _, n, _ in got["terms"].values()), {k: v[1] for k, v in got["terms"].items()}
    s = got["samples"]
    assert {x.kind for x in s} == {"gsm8k", "free", "nobrief"} and any(x.fallback for x in s)
    assert any(x.nll for x in s) and any(not x.nll for x in s) and any(x.lm > 1 for x in s)


def test_targets_equal(step):
    got, ref = step
    assert got["targets"] == ref["full"]["targets"]


TERMS = ["hide", "match", "lm", "kl", "act_anchor", "stay", "anchor", "cap_nll", "cap_kl", "cap_hide"]
TOL = 2e-5


@pytest.mark.parametrize("name", TERMS)
def test_term_gradient_equals_research(step, name):
    got, ref = step
    if name == "cap_hide":
        g = ref["hide+cap_nll+cap_hide"]["grad"]
        want = {n: g[n] - ref["hide"]["grad"][n] - ref["cap_nll"]["grad"][n] for n in g}
    else:
        want = ref[name]["grad"]
    err, size = rel(got["terms"][name][2], want)
    print(f"TERM {name:11s} n={got['terms'][name][1]:4d} value={got['terms'][name][0]:.6f} |g|={size:.4e} rel_err={err:.1e}")
    assert size > 0 and err < TOL


def test_term_values_equal_research(step):
    got, ref = step
    v = {k: x[0] for k, x in got["terms"].items()}
    for k in ("hide", "match", "lm", "act_anchor", "stay"):  # the only non-zero term of that run's train/loss
        r = ref[k]["rec"]["train/loss"]
        print("VALUE", k, v[k], r)
        assert v[k] == pytest.approx(r, rel=1e-4), k
    assert v["kl"] == pytest.approx(0.3 * ref["full"]["rec"]["train/kl"], rel=1e-4)
    assert v["anchor"] == pytest.approx(0.5 * ref["full"]["rec"]["anchor/kl"], rel=1e-4)
    for k in ("cap_gen/n_train", "cap_gen/n_kl_only", "cap_gen/n_fallback"):
        if k in ref["full"]["rec"]:
            key = k.replace("/n_", "/") + "_n"
            assert got["log"][key] == ref["full"]["rec"][k], k


def test_full_step_equals_research(step):
    got, ref = step
    e0, s0 = rel(got["noclip"], ref["full_noclip"]["grad"])
    e1, s1 = rel(got["grad"], ref["full"]["grad"])
    e2, _ = rel(got["after"], ref["full"]["after"])
    r = ref["full"]["rec"]
    print(f"FULL unclipped rel_err={e0:.1e} |g|={s0:.4e}; clipped rel_err={e1:.1e} |g|={s1:.4e}; params {e2:.1e}")
    print("CLIP", got["log"]["grad_norm_hide"], r["grad_norm_hide"], got["log"]["hide_clip_coef"], r["hide_clip_coef"],
          got["log"]["grad_norm"], r["grad_norm"])
    assert r["hide_clip_coef"] < 1.0 and r["grad_norm"] > 1.0  # both clips act
    assert e0 < TOL and e1 < TOL
    assert got["log"]["grad_norm_hide"] == pytest.approx(r["grad_norm_hide"], rel=1e-3)
    assert got["log"]["hide_clip_coef"] == pytest.approx(r["hide_clip_coef"], rel=1e-3)
    assert float(got["log"]["grad_norm"]) == pytest.approx(r["grad_norm"], rel=1e-3)
    d = max(float((got["after"][n] - ref["full"]["after"][n]).abs().max()) for n in got["after"])
    print("PARAM max abs diff / lr", d / LR)
    assert d < 0.05 * LR


def test_lr_schedule_equals_research(step):
    _, ref = step
    for name in ("k03q", "k03"):
        s = preset(name).schedule()
        assert PRESETS[name] is not None and s is not None
        lrs = [s.lr * s.factor(k) for k in range(len(ref["lr"][name]))]
        print("LR", name, [f"{lrs[k]:.3e}" for k in (0, 9, len(lrs) - 60, len(lrs) - 2)])
        assert lrs == pytest.approx(ref["lr"][name], rel=1e-9)
