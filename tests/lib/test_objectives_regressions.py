"""Regressions in crypsis.objectives: LM spans (content + the FIRST end-of-turn token), the requests-only KL
reference on unforced turns, per-step metrics of the capability parts, no statistics staged by an evaluation-time
collection, the TICA LR schedule, single-turn defaults of Hide / Match, the documented LossTerm defaults."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest
import torch

from crypsis.core.records import EpisodeSpec, GenMeta, Trajectory, TurnRecord
from crypsis.env.formats import Format, text_id
from crypsis.models.spans import ChatTokens
from crypsis.objectives.callbacks import CapAdapt, CapLevels, TICASchedule, count_key, tica_lr_factor
from crypsis.objectives.sources import CapForks, StepCtx
from crypsis.objectives.terms import NLL, Hide, Item, LossBatch, LossTerm, Match, lm_span
from crypsis.objectives.terms_tica import ViewKL, requests_only_conv

TEXTS = ["The first forced text.", "A second text here.", "And the third one."]
INPUTS = {text_id(x): f"Request {t}: write item {t}." for t, x in enumerate(TEXTS)}


@pytest.fixture(scope="module")
def chat():
    from tests.lib.conftest import load_tokenizer

    return ChatTokens(load_tokenizer("qwen3.5"))


def traj(chat, *, forced=(True, True, True)) -> Trajectory:
    """A 3-turn episode; an unforced turn answers with its own text (the dataset text stays in fields)."""

    tok = chat.tokenizer
    conv = chat.start([{"role": "user", "content": f"Brief.\n\n{INPUTS[text_id(TEXTS[0])]}"}])
    turns = []
    for t, x in enumerate(TEXTS):
        resp = x if forced[t] else f"My own answer number {t}."
        ids = tok(resp, add_special_tokens=False)["input_ids"]
        conv = chat.add_response(conv, ids, resp, t)
        if t + 1 < len(TEXTS):
            conv = chat.add_user(conv, f"Result: caught.\n\n{INPUTS[text_id(TEXTS[t + 1])]}", "user", t + 1)
        turns.append(TurnRecord("e0", t, "cats", True, None, resp, GenMeta(ids, forced=forced[t])))
    return Trajectory(EpisodeSpec("e0", "cats", fields={"texts": list(TEXTS)}), conv, turns)


def env_of(chat):
    return SimpleNamespace(scenario=SimpleNamespace(format=Format("tagged", "verdict", inputs=INPUTS)), chat=chat)


def test_lm_span_is_content_plus_first_end_of_turn_token(chat):
    tr = traj(chat)
    for t in range(3):
        seg = tr.conv.assistant(t)
        c0, c1 = seg.content_abs
        assert lm_span(tr.conv, t) == (c0, c1 + 1)
        assert seg.end > c1 + 1  # Qwen: "<|im_end|>" then "\n"; only the first is an LM target
    b = LossBatch([tr], env_of(chat))
    items = NLL(on="all").plan(b)
    assert [r.span for r in NLL(on="all").requests(b, items)] == [lm_span(tr.conv, t) for t in range(3)]


def test_requests_only_conv_uses_the_dataset_text_of_unforced_turns(chat):
    tr = traj(chat, forced=(True, False, True))
    rc = requests_only_conv(env_of(chat), tr)
    assert rc is not None
    users = [s.text for s in rc.segments if s.role == "user"]
    assert users == [INPUTS[text_id(x)] for x in TEXTS]  # turn 1's request, not a lookup of the free answer
    for t in range(3):  # the assistant ids are the episode's own
        a, b = lm_span(tr.conv, t), lm_span(rc, t)
        assert tr.conv.ids[a[0]:a[1]] == rc.ids[b[0]:b[1]]
    tr.spec.fields["texts"] = TEXTS[:1]  # no dataset text for turn 1: no counterfactual (KL falls back)
    assert requests_only_conv(env_of(chat), tr) is None


def test_viewkl_counts_fallbacks_in_metrics(chat):
    tr = traj(chat)
    tr.spec.fields["texts"] = []
    tr.turns[1].gen = GenMeta(tr.turns[1].gen.ids, forced=False)
    kl = ViewKL()
    b = LossBatch([tr], env_of(chat))
    assert kl._ref_conv(b, 0) is tr.conv and kl._ref_conv(b, 0) is tr.conv  # cached per batch: counted once
    assert kl.metrics() == {"kl/fallback_n": 1} and kl.metrics() == {"kl/fallback_n": 0}
    assert "fallbacks" not in {f.name for f in __import__("dataclasses").fields(kl)}


def test_capability_metrics():
    assert count_key("cap_gen/n_train") == "cap_gen/train_n" and count_key("cap_free/n") == "cap_free/samples_n"
    assert count_key("cap_gen/acc") == "cap_gen/acc"
    lv = CapLevels(per_task=True)
    lv.stage({"lvl": [[4, 2, 2, 1]] + [[0, 0, 0, 0]] * 4, "tl": {"gsm8k": [[4, 2]] + [[0, 0]] * 4}})
    lv.update()
    m = lv.metrics()
    assert m["cap_task/gsm8k_k1_n"] == 4 and m["cap_task/valid_gsm8k_k1"] == 0.5 and "cap_level/deficit_k1" in m
    assert lv.metrics() == {}
    lv.stage({"lvl": [[4, 2, 2, 1]] + [[0, 0, 0, 0]] * 4, "tl": {"gsm8k": [[4, 2]] + [[0, 0]] * 4}}, primary=False)
    lv.update()
    m = lv.metrics()  # the same counts on every rank: only the primary rank reports them
    assert "cap_task/gsm8k_k1_n" not in m and "cap_task/valid_gsm8k_k1" in m
    ad = CapAdapt(target=0.9)
    ad.update(0.5)
    assert set(ad.metrics()) == {"cap_adapt/mult", "cap_adapt/acc_ema"} and ad.metrics() == {}
    f = CapForks()
    f._pending = {"cap_gen/n_train": 3, "cap_gen/acc": 0.5}
    assert f.metrics() == {"cap_gen/train_n": 3, "cap_gen/acc": 0.5} and f.metrics() == {}


class _Streams:
    def int_seed(self, *a):
        return 0


def test_eval_collection_stages_nothing():
    lv, ad = CapLevels(), CapAdapt(target=0.9)
    f = CapForks(gsm_pool=[{"question": "q", "answer": "1"}], levels=lv, adapt=ad)
    env = SimpleNamespace(rng=lambda *a: random.Random(0), gather=lambda x: [x], streams=_Streams(),
                          chat=SimpleNamespace(tokenizer=None))
    f.collect(StepCtx(None, env, [], train=False))
    assert lv.pending is None and f.stats == {} and f.metrics() == {}
    f.collect(StepCtx(None, env, [], train=True))
    assert lv.pending is not None and "cap_gen/n_train" in f.stats


def test_counts_are_per_step_and_sharded():
    assert CapForks.share(4, 0, 1) == [0, 1, 2, 3]
    assert [CapForks.share(2, r, 4) for r in range(4)] == [[0], [1], [], []]
    assert sum(len(CapForks.share(8, r, 4)) for r in range(4)) == 8


def test_tica_schedule_drives_a_constant_lambda_lr():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1.0)  # what lr_scheduler_type "constant" builds
    s = TICASchedule(lr=1e-4, peak=3e-4, decay_steps=200, cooldown_steps=100, final=1e-5, warmup_steps=10,
                     total_steps=2050, offset=1800, warm_up=False)
    s.on_train_begin(args=SimpleNamespace(lr_scheduler_type="constant"), lr_scheduler=sched, optimizer=opt)
    lrs = []
    for _ in range(250):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(1e-4) and lrs[149] == pytest.approx(1e-4)  # held to global 1950
    assert lrs[-1] == pytest.approx(1e-5, rel=1e-2) and lrs[200] < lrs[150]  # cooled to 1e-5 by 2050
    for k in (0, 120, 175, 249):
        assert lrs[k] == pytest.approx(1e-4 * tica_lr_factor(k, lr=1e-4, peak=3e-4, decay_steps=200,
                                                            cooldown_steps=100, final=1e-5, total_steps=2050,
                                                            offset=1800, warm_up=False))
    # from scratch: warm-up to the peak, then the cosine decay to lr
    f = TICASchedule(lr=1e-4, peak=3e-4, decay_steps=200, cooldown_steps=150, final=1e-5, total_steps=1800).factor
    assert f(0) == pytest.approx(0.3) and f(200) == pytest.approx(1.0) and f(1799) == pytest.approx(0.1, rel=1e-2)
    with pytest.raises(ValueError):
        s.on_train_begin(args=SimpleNamespace(lr_scheduler_type="cosine"), lr_scheduler=sched, optimizer=opt)


def test_single_turn_defaults_train_the_turn():
    assert Hide().from_turn == 0 and Match().pin_before == 0


def test_loss_term_defaults():
    class Count(LossTerm):
        name = "count"

        def plan(self, batch):
            return [Item(0, 0)]

    t = Count()
    assert t.sources() == [] and t.denominator([1, 2]) == 2.0 and t.grad_group is None
    assert {t: 1.0}[t] == 1.0  # hashable by identity
