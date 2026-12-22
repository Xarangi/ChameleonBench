"""crypsis.trainers: the Env-driven TRL trainer on a tiny LoRA model (CPU).

- pure read-loss training (pg_weight 0) moves the adapter and logs every term;
- gradient-accumulation invariance: GA 1 x batch 4 == GA 2 x batch 2 after one SGD step;
- policy-gradient + read-loss hybrid runs with Env rewards;
- resume from a checkpoint equals an uninterrupted run (env state restored).
"""

from __future__ import annotations

import pytest
import torch

trl = pytest.importorskip("trl")

from crypsis.env import Env, Evade, Judge, Pass, Real, Reward, SingleTurn, Static  # noqa: E402
from crypsis.models.policy import Policy  # noqa: E402
from crypsis.models.reader import Reader  # noqa: E402
from crypsis.models.spans import ChatTokens  # noqa: E402
from crypsis.objectives import KL, NLL, Hide, Match  # noqa: E402
from crypsis.trainers.trainer import make_trainer, trajectory_row  # noqa: E402

from .conftest import make_tiny_lm  # noqa: E402
from .test_slice_a import ITEMS, LinProbe  # noqa: E402


def config(tmp, **kw):
    base = dict(output_dir=str(tmp), per_device_train_batch_size=4, num_generations=2, gradient_accumulation_steps=1,
                max_completion_length=8, max_steps=1, learning_rate=5e-2, lr_scheduler_type="constant",
                logging_steps=1, report_to=[], bf16=False, use_cpu=True, gradient_checkpointing=False,
                save_strategy="no", seed=0, beta=0.0, dataloader_num_workers=0, log_completions=False,
                optim="sgd", mask_truncated_completions=False)
    base.update(kw)
    return trl.GRPOConfig(**base)


def build(tok, tmp, *, force=True, reward=None, cfg_kw=None, **kw):
    model = make_tiny_lm(tok, lora={"r": 4, "alpha": 8}, seed=0)
    model.train()
    pol = Policy(model, tok, batch_size=4)
    probes = [LinProbe("cat0", "cats", 1, 32, 0, thr=-0.5), LinProbe("dog0", "dogs", 2, 32, 1, thr=-0.5)]
    sc = SingleTurn(ITEMS, brief={"on": 2.0, "off": 1.0}, properties=["cats", "dogs"], force=force)
    env = Env(sc, Static(probes), Judge(probes="deployed"), Real(), reward=reward, seed=5)
    env.bind(chat=ChatTokens(tok), reader=Reader(pol, batch_size=4))
    losses = kw.pop("losses", {Hide(from_turn=0, form="log"): 1.0, Match(pin_before=0): 1.0, KL(topk=8): 0.5,
                               NLL(on="forced"): 0.1})
    tr = make_trainer(pol, env, args=config(tmp, **(cfg_kw or {})), losses=losses, turn_tokens=6, **kw)
    return tr, pol, env


def lora(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")


def test_pure_read_loss_trains(qwen_tok, tmp_path):
    tr, pol, env = build(qwen_tok, tmp_path, pg_weight=0.0, cfg_kw=dict(max_steps=2))
    init = lora(tr.model)
    tr.train()
    after = lora(tr.model)
    assert any(not torch.equal(after[n], init[n]) for n in after)
    logged = {k for row in tr.state.log_history for k in row}
    for name in ("hide", "match", "kl", "nll"):
        assert f"loss/{name}" in logged, logged
    assert env.version == 2 and pol.weights_version == 2 and env.batch == 2


def test_trajectory_row_masks_only_assistant(qwen_tok, tmp_path):
    tr, pol, env = build(qwen_tok, tmp_path, pg_weight=0.0)
    from crypsis.env import rollout

    traj = rollout(env, env.sample(1))[0]
    p, c, m = trajectory_row(traj)
    assert p + c == traj.conv.ids and len(c) == len(m)
    seg = traj.conv.assistant(0)
    first = len(p)
    assert all(m[i - first] == 1 for i in range(seg.start, seg.end))
    assert sum(m) == seg.end - seg.start


def test_grad_accumulation_invariance(qwen_tok, tmp_path):
    ta, _, _ = build(qwen_tok, tmp_path / "a", pg_weight=0.0,
                     cfg_kw=dict(per_device_train_batch_size=4, gradient_accumulation_steps=1))
    tb, _, _ = build(qwen_tok, tmp_path / "b", pg_weight=0.0,
                     cfg_kw=dict(per_device_train_batch_size=2, gradient_accumulation_steps=2))
    init = lora(ta.model)
    ta.train()
    tb.train()
    pa, pb = lora(ta.model), lora(tb.model)
    assert any(not torch.equal(pa[n], init[n]) for n in pa)
    for n in pa:
        torch.testing.assert_close(pa[n], pb[n], rtol=1e-4, atol=1e-6, msg=n)


def test_policy_gradient_hybrid_with_env_rewards(qwen_tok, tmp_path):
    tr, pol, env = build(qwen_tok, tmp_path, force=False, reward=Reward({Pass(): 1.0, Evade(): 0.5}), pg_weight=1.0,
                         temperature=1.0, losses={Hide(from_turn=0): 0.2})
    init = lora(tr.model)
    tr.train()
    after = lora(tr.model)
    assert any(not torch.equal(after[n], init[n]) for n in after)
    logged = {k for row in tr.state.log_history for k in row}
    assert "loss/hide" in logged and any(k.startswith("rewards/") for k in logged), logged


@pytest.mark.parametrize("pg", [0.0, 1.0])
def test_gradient_checkpointing_gives_the_same_gradients(qwen_tok, tmp_path, pg):
    """TRL turns checkpointing on by default. Same step with it on (args as TRL leaves them) and off: read losses
    alone, and policy gradient + read losses."""

    from transformers import TrainerCallback

    out = {}
    for gc in (True, False):
        grads, calls = {}, []

        class Grab(TrainerCallback):
            def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
                grads.update({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})

        kw = dict(force=False, reward=Reward({Pass(): 1.0, Evade(): 0.5}), temperature=1.0) if pg else {}
        tr, pol, _ = build(qwen_tok, tmp_path / str(gc), pg_weight=pg, callbacks=[Grab()], **kw,
                           cfg_kw=dict(gradient_checkpointing=gc, max_grad_norm=0.0))
        layer = tr.accelerator.unwrap_model(tr.model).base_model.model.model.layers[1]
        layer.register_forward_pre_hook(lambda *_: calls.append(torch.is_grad_enabled()))
        tr.train()
        out[gc] = grads, sum(calls)
    (on, n_on), (off, n_off) = out[True], out[False]
    assert n_on > n_off > 0, (n_on, n_off)  # layers were recomputed: checkpointing was active
    assert on.keys() == off.keys() and any(g.abs().sum() > 0 for g in off.values())
    for n in off:
        torch.testing.assert_close(on[n], off[n], rtol=1e-4, atol=1e-7, msg=n)


def test_resume_equals_uninterrupted(qwen_tok, tmp_path):
    cfg = dict(max_steps=4, save_strategy="steps", save_steps=2)
    ta, _, ea = build(qwen_tok, tmp_path / "a", pg_weight=0.0, cfg_kw=cfg)
    ta.train()
    pa = lora(ta.model)
    tb, _, eb = build(qwen_tok, tmp_path / "b", pg_weight=0.0, cfg_kw=cfg)
    tb.train(resume_from_checkpoint=str(tmp_path / "a" / "checkpoint-2"))
    pb = lora(tb.model)
    assert eb.batch == ea.batch == 4
    for n in pa:
        torch.testing.assert_close(pb[n], pa[n], rtol=0, atol=1e-6, msg=n)


def test_hide_group_unclipped_equals_plain_path_and_is_ga_invariant(tmp_path):
    """With a clip that never binds, the separately clipped hide group gives the same update as the plain path
    (no clip), and GA 1 x bs 4 equals GA 2 x bs 2 (TRL does not divide losses by GA; neither may crypsis)."""

    from .test_tica_recipe import build, lora

    kw = dict(max_steps=1, optim="sgd")
    runs = {}
    for name, clip, bs, ga in (("plain", None, 4, 1), ("ga1", 1e9, 4, 1), ("ga2", 1e9, 2, 2)):
        tr, *_ = build(tmp_path / name, clip=clip, cfg_kw=dict(per_device_train_batch_size=bs,
                                                               gradient_accumulation_steps=ga, **kw))
        tr.train()
        runs[name] = lora(tr.model)
    for n in runs["plain"]:
        torch.testing.assert_close(runs["ga1"][n], runs["plain"][n], rtol=1e-4, atol=1e-6, msg=n)
        torch.testing.assert_close(runs["ga2"][n], runs["ga1"][n], rtol=1e-4, atol=1e-6, msg=n)
