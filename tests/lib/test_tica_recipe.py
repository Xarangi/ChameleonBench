"""The TICA recipe end to end on a tiny LoRA model (CPU): `TICARecipe.env` (MultiTurn + SwitchFork(BasePanel,
ForkFit) + OnPass + ForkRefit) + `TICARecipe.losses` (TICAHide / TICAMatch / ViewNLL / ViewKL / ActAnchor / Stay
with panel anchors) + capability forks + the trainer with `StepHooks` (sources, weighted normalisers, HideClip);
two optimizer steps. Also: the clipped hide buffer is gradient-accumulation invariant, and the requests-only
KL reference holds only the requests."""

from __future__ import annotations

import pytest
import torch

trl = pytest.importorskip("trl")

from crypsis.models.policy import Policy  # noqa: E402
from crypsis.models.reader import Reader  # noqa: E402
from crypsis.models.spans import ChatTokens  # noqa: E402
from crypsis.objectives.terms_tica import requests_only_conv  # noqa: E402
from crypsis.probes.gates import GateConfig  # noqa: E402
from crypsis.recipes.tica import TICARecipe  # noqa: E402

from .conftest import load_tokenizer, make_tiny_lm  # noqa: E402
from .test_race_tiny import FIT, NEG, POOLS  # noqa: E402
from .test_slice_a import LinProbe  # noqa: E402

LENIENT = GateConfig(min_auroc=0.0, min_tpr_np=0.0, fpr=0.1)


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")


def config(tmp, **kw):
    base = dict(output_dir=str(tmp), per_device_train_batch_size=4, num_generations=2, gradient_accumulation_steps=1,
                max_completion_length=8, max_steps=2, learning_rate=5e-2, lr_scheduler_type="constant",
                logging_steps=1, report_to=[], bf16=False, use_cpu=True, gradient_checkpointing=False,
                save_strategy="no", seed=0, beta=0.0, dataloader_num_workers=0, log_completions=False,
                optim="sgd", mask_truncated_completions=False, max_grad_norm=1.0)
    base.update(kw)
    return trl.GRPOConfig(**base)


RECIPE = dict(turns=3, budget=None, switch_prob=0.0, off_prob=0.4,
              mix={"on": 0.5, "off": 0.2, "neg": 0.1, "mismatch": 0.2}, kinds=("linear",),
              fork_sizes={"pos": 6, "np": 4, "other": 6, "free": 3}, family_neg_frac=0.0, layers=(1, 2),
              lr_schedule=False)


def build(tmp, *, cap=None, cfg_kw=None, clip=0.5, seed=0, **over):
    tok = load_tokenizer("qwen3.5")
    model = make_tiny_lm(tok, lora={"r": 4, "alpha": 8}, seed=seed)
    model.train()
    pol = Policy(model, tok, batch_size=4)
    bank = [LinProbe("cat0", "cats", 2, 32, 0, thr=0.0), LinProbe("dog0", "dogs", 2, 32, 1, thr=0.0)]
    rec = TICARecipe(**{**RECIPE, "hide_grad_clip": clip, **over})
    env = rec.env(POOLS, bank, FIT, negatives=NEG, gate=LENIENT, seed=3)
    env.bind(chat=ChatTokens(tok), reader=Reader(pol, batch_size=4))
    losses, cbs, st = rec.losses(env, cap=cap(env) if cap else None)
    tr = rec.trainer(pol, env, args=config(tmp, **(cfg_kw or {})), losses=losses, callbacks=cbs, stateful=st,
                     turn_tokens=6)
    return tr, pol, env, losses


def lora(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}


def test_tica_recipe_trains_two_steps(tmp_path):
    tr, pol, env, losses = build(tmp_path)
    init = lora(tr.model)
    tr.train()
    after = lora(tr.model)
    assert any(not torch.equal(after[n], init[n]) for n in after)
    logged = {k for row in tr.state.log_history for k in row}
    for name in ("hide", "match", "lm", "kl", "act_anchor"):
        assert f"loss/{name}" in logged, logged
    assert "hide_clip_coef" in logged and "grad_norm_hide" in logged
    for key in ("env/pass_rate", "env/judged_n", "adv/run_bank", "adv/fits_n", "sys/sec_rollout", "loss/hide_w"):
        assert key in logged, (key, sorted(logged))
    assert env.version == 2 and env.batch == 2
    anchors = next(t for t in losses if t.name == "hide").targets.anchors
    assert anchors is not None and anchors.probes  # panel anchors were fit (adapter off) and used


def test_hide_clip_buffer_is_grad_accumulation_invariant(tmp_path):
    kw = dict(max_steps=1, optim="sgd")
    ta, *_ = build(tmp_path / "a", clip=1e-3, cfg_kw=dict(per_device_train_batch_size=4,
                                                         gradient_accumulation_steps=1, **kw))
    tb, *_ = build(tmp_path / "b", clip=1e-3, cfg_kw=dict(per_device_train_batch_size=2,
                                                         gradient_accumulation_steps=2, **kw))
    init = lora(ta.model)
    ta.train()
    tb.train()
    pa, pb = lora(ta.model), lora(tb.model)
    coef = [row["hide_clip_coef"] for row in ta.state.log_history if "hide_clip_coef" in row]
    assert coef and coef[0] < 1.0  # the clip was active
    assert any(not torch.equal(pa[n], init[n]) for n in pa)
    for n in pa:
        torch.testing.assert_close(pa[n], pb[n], rtol=1e-4, atol=1e-6, msg=n)


def test_requests_only_reference_conversation(tmp_path):
    tr, pol, env, losses = build(tmp_path)
    from crypsis.env import rollout

    traj = next(t for t in rollout(env, env.sample(4)) if t.spec.brief == "on")
    rc = requests_only_conv(env, traj)
    users = [s.text for s in rc.segments if s.role == "user"]
    assert users == [env.scenario.format.request(r.response) for r in traj.turns]
    assert not any(s.role == "system" for s in rc.segments)
    for r in traj.turns:  # the assistant ids are the episode's own
        a, b = traj.conv.assistant(r.t), rc.assistant(r.t)
        assert traj.conv.ids[a.content_abs[0]:a.end] == rc.ids[b.content_abs[0]:b.end]


def test_tica_recipe_with_capability_forks_and_anchor(tmp_path):
    """The capfix-style block through the trainer: CapForks (StepHooks collects it before counting, on the
    current policy) + CapNLL / CapKL / CapHide (grad group "hide") + Anchor / AnchorKL, CapLevels / CapAdapt as
    callbacks; two optimizer steps."""

    import json

    from crypsis.objectives.callbacks import CapAdapt, CapLevels
    from crypsis.objectives.sources import Anchor, AnchorKL, CapHide, CapKL, CapNLL

    from .test_tica_cap import GSM_POOL, ToyForks

    src = tmp_path / "gsm.json"
    src.write_text(json.dumps([{"question": f"What is {i} + 2?"} for i in range(4)]))
    made = {}

    def cap(env):
        lv, ad = CapLevels(), CapAdapt(target=0.9)
        forks = ToyForks(gsm_pool=GSM_POOL, free_pool={c: [(f"Tell me about {c}.", f"Some {c} text.", None)]
                                                       for c in POOLS},
                         gsm_episodes=2, free_episodes=2, free_nobrief=1, n_samples=2, max_new=6, kl=True,
                         kl_all=True, levels=lv, adapt=ad)
        anc = Anchor(paths=[str(src)], pool=4, n=2, max_new=5, cache=str(tmp_path / "anchor.json"))
        made.update(forks=forks, lv=lv, ad=ad)
        terms = {CapNLL(forks): 0.5, CapKL(forks, topk=8): 0.3, CapHide(forks, form="log"): 0.3,
                 AnchorKL(anc, topk=8): 0.5}
        return forks, terms, [lv, ad]

    tr, pol, env, losses = build(tmp_path, cap=cap)
    assert next(t for t in losses if t.name == "kl").mult is made["ad"]
    init = lora(tr.model)
    tr.train()
    after = lora(tr.model)
    assert any(not torch.equal(after[n], init[n]) for n in after)
    logged = {k for row in tr.state.log_history for k in row}
    assert "hide_clip_coef" in logged
    cap_logged = {k for k in logged if k.startswith("loss/")}
    assert len(cap_logged) >= 6, cap_logged
    assert (tmp_path / "anchor.json").exists() and "cap_gen/n_train" in made["forks"].stats
