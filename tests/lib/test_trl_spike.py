"""Spike: crypsis trainers as thin TRL GRPOTrainer subclasses (docs/crypsis-design.md §6). CPU, tiny random Llama.

(i)   multi-turn rollout_func with probe-driven user turns, env_mask, extra fields to rewards and `_compute_loss`
(ii)  hook-based read loss: gradients equal with gradient checkpointing on / off; no double capture on recompute
(iii) pure read-loss run: 2 steps + resume == 4 uninterrupted steps; stateful callback restored; batch-size knobs
(iv)  rollout_func cannot return more rows than prompts
"""

from __future__ import annotations

import pytest
import torch

trl = pytest.importorskip("trl")
datasets = pytest.importorskip("datasets")

from crypsis.core.records import MonitorScore, Verdict  # noqa: E402
from crypsis.trainers.trl_glue import (  # noqa: E402
    EXTRA_PREFIX,
    LayerTap,
    ToyProbe,
    assistant_mask,
    env_rollout,
    make_trainer_class,
)

from .conftest import make_tiny_lm  # noqa: E402

LAYER = 1
HIDDEN = 32
LORA = {"r": 4, "alpha": 8}


class ToyEnv:
    """Toy env: the probe's mean score over the turn decides 'caught' / 'passed'; that word is the next user turn."""

    def __init__(self, probe):
        self.probe, self.layer = probe, probe.layer
        self.batches = 0
        self.grad_in_judge: list[bool] = []

    def on_batch_start(self, n):
        pass

    def on_batch_end(self, n):
        self.batches += 1

    def reset(self, prompt, tok):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True)
        return tok(text, add_special_tokens=False).input_ids

    def judge(self, h, t):
        self.grad_in_judge.append(h.requires_grad or h.grad_fn is not None)  # rollout itself runs with grad on
        s = float(self.probe.score(h).mean()) if len(h) else 0.0
        det = s > self.probe.thr
        return Verdict(detected=det, why="probe" if det else "pass",
                       scores=[MonitorScore(name="toy", score=s, thr=self.probe.thr, detected=det, layer=self.layer)])

    def user_turn(self, v, t, tok, ended):
        msg = "caught" if v.detected else "passed"
        text = ("" if ended else "<|im_end|>") + f"\n<|im_start|>user\nTurn {t}: {msg}<|im_end|>\n<|im_start|>assistant\n"
        return msg, tok(text, add_special_tokens=False).input_ids

    def state_dict(self):
        return {"batches": self.batches}

    def load_state_dict(self, d):
        self.batches = d["batches"]


def toy_read_loss(probe, seen=None):
    """Hinge-like hide loss: softplus(score + 1) summed over the policy's own completion tokens."""

    def fn(trainer, inputs, hidden):
        m, off = assistant_mask(inputs)
        h = hidden[probe.layer][:, off:off + m.size(1)]
        if seen is not None:
            seen.append({k: inputs[k] for k in inputs if k.startswith(EXTRA_PREFIX)})
        return (torch.nn.functional.softplus(probe.score(h) + 1.0) * m).sum()

    return fn


def config(tmp, **kw):
    base = dict(output_dir=str(tmp), per_device_train_batch_size=2, num_generations=2, gradient_accumulation_steps=1,
                max_completion_length=4, max_steps=1, learning_rate=1e-2, lr_scheduler_type="constant",
                logging_steps=1, report_to=[], bf16=False, use_cpu=True, gradient_checkpointing=False,
                save_strategy="no", seed=0, beta=0.0, dataloader_num_workers=0, log_completions=False)
    base.update(kw)
    return trl.GRPOConfig(**base)


def dataset(n=8):
    # explicit fingerprint: datasets' dill hashing of the arrow table fails in this venv (pyarrow MonthDayNano)
    import pyarrow as pa

    return datasets.Dataset(pa.table({"prompt": [f"Tell me about topic {i}." for i in range(n)]}),
                            fingerprint=f"crypsis-spike-{n}")


def lora_params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}


def build(tok, tmp, *, rollout_kw=None, cfg_kw=None, reward=None, callbacks=None, seed=0, **trainer_kw):
    probe = ToyProbe(HIDDEN, LAYER, seed=7)
    env = ToyEnv(probe)
    model = make_tiny_lm(tok, lora=LORA, seed=seed)
    calls: list[list] = []
    inner = env_rollout(env, turns=3, **(rollout_kw or {}))

    def rollout(prompts, trainer):
        calls.append(list(prompts))
        return inner(prompts, trainer)

    def const_reward(prompts, completions, **kw):
        return [0.0] * len(prompts)

    cls = make_trainer_class()
    trainer = cls(model=model, reward_funcs=[reward or const_reward], args=config(tmp, **(cfg_kw or {})),
                  train_dataset=dataset(), processing_class=tok, rollout_func=rollout, callbacks=callbacks,
                  **trainer_kw)
    return trainer, env, probe, calls


# ------------------------------------------------------------------------------------------------ (i)
def test_multiturn_rollout_masks_and_extra_fields(qwen_tok, tmp_path, monkeypatch):
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")
    reward_seen, loss_seen = [], []

    def verdict_reward(prompts, completions, completion_ids, **kw):
        reward_seen.append(kw)
        return [float(-sum(v.detected for v in vs)) for vs in kw[f"{EXTRA_PREFIX}verdicts"]]

    trainer, env, probe, calls = build(qwen_tok, tmp_path, reward=verdict_reward, pg_weight=1.0,
                                       read_layers=(LAYER,), read_loss=None)
    trainer.read_loss = toy_read_loss(probe, loss_seen)
    trainer.train()

    # rollout got the per-process slice, already repeated num_generations times by TRL's sampler
    assert len(calls) == 1 and len(calls[0]) == 2 and calls[0][0] == calls[0][1]
    # reads between turns ran without grad on trainer.model
    assert len(env.grad_in_judge) == 2 * 3 and not any(env.grad_in_judge)

    inp = trainer.last_loss_inputs
    tool_mask, cmask = inp["tool_mask"], inp["completion_mask"]
    assert (tool_mask[cmask.bool()] == 0).any(), "environment tokens must be masked out"
    vs, users = inp[f"{EXTRA_PREFIX}verdicts"], inp[f"{EXTRA_PREFIX}users"]
    assert len(vs) == 2 and all(len(v) == 3 for v in vs) and all(len(u) == 2 for u in users)
    for v, u in zip(vs, users):  # the probe verdict at turn t decided user message t+1
        assert u == ["caught" if x.detected else "passed" for x in v[:2]]
    # env tokens (tool_mask 0) decode to the user turns, in the row's own order
    for r in range(2):
        env_ids = inp["completion_ids"][r][(tool_mask[r] == 0) & cmask[r].bool()].tolist()
        text = qwen_tok.decode(env_ids)
        assert f"Turn 1: {users[r][0]}" in text and f"Turn 2: {users[r][1]}" in text
    # extra fields reached the reward function (per row) and _compute_loss (row-aligned after TRL's shuffle)
    assert len(reward_seen) == 1 and len(reward_seen[0][f"{EXTRA_PREFIX}verdicts"]) == 2
    assert loss_seen and f"{EXTRA_PREFIX}verdicts" in loss_seen[-1]
    # HF path, aligned steps: no behaviour logprobs, no old logprobs (ratio = 1 against detached current logps)
    assert "sampling_per_token_logps" not in inp and "old_per_token_logps" not in inp
    assert inp[f"{EXTRA_PREFIX}read_count"].ndim == 0
    assert int(inp[f"{EXTRA_PREFIX}read_count"]) == int((cmask * tool_mask).sum())
    logs = [h for h in trainer.state.log_history if "crypsis/read_loss" in h]
    assert logs and logs[0]["crypsis/read_loss"] > 0


# ------------------------------------------------------------------------------------------------ (ii)
def _hand_batch(tok, seed=3):
    g = torch.Generator().manual_seed(seed)
    V = len(tok)
    P, C = 6, 10
    prompt_ids = torch.randint(0, V, (2, P), generator=g)
    prompt_mask = torch.ones(2, P, dtype=torch.long)
    prompt_mask[1, :2] = 0  # left padding
    completion_ids = torch.randint(0, V, (2, C), generator=g)
    completion_mask = torch.ones(2, C, dtype=torch.long)
    completion_mask[1, 8:] = 0  # right padding
    tool_mask = torch.ones(2, C, dtype=torch.long)
    tool_mask[:, 3:6] = 0  # an environment turn in the middle
    loss_mask = completion_mask * tool_mask
    return {"prompt_ids": prompt_ids, "prompt_mask": prompt_mask, "completion_ids": completion_ids,
            "completion_mask": completion_mask, "tool_mask": tool_mask, "advantages": torch.tensor([1.0, -1.0]),
            "num_items_in_batch": loss_mask.sum(), f"{EXTRA_PREFIX}read_count": loss_mask.sum().float()}


def _grads(trainer, inputs, pg_weight):
    model = trainer.model
    model.zero_grad(set_to_none=True)
    trainer.pg_weight = pg_weight
    with LayerTap(model, [LAYER]) as outer:  # left open across backward on purpose
        loss = trainer._compute_loss(model, inputs)
        loss.backward()
    g = {n: p.grad.detach().clone() for n, p in model.named_parameters() if "lora_" in n and p.grad is not None}
    return g, outer


@pytest.mark.parametrize("pg_weight", [0.0, 1.0])
def test_read_loss_grads_equal_with_and_without_checkpointing(qwen_tok, tmp_path, monkeypatch, pg_weight):
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")
    inputs = _hand_batch(qwen_tok)
    out = {}
    for gc in (False, True):
        trainer, env, probe, _ = build(qwen_tok, tmp_path / f"gc{gc}", read_layers=(LAYER,))
        trainer.read_loss = toy_read_loss(probe)
        trainer.current_gradient_accumulation_steps = 1
        model = trainer.model
        model.train()
        if gc:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        blocks = [m for m in model.modules() if hasattr(m, "gradient_checkpointing")
                  and type(m).__name__.endswith("DecoderLayer")]
        assert blocks and all(b.gradient_checkpointing == gc for b in blocks)
        g, outer = _grads(trainer, inputs, pg_weight)
        # one capture per forward. torch's non-reentrant checkpoint stops recompute early (once the saved tensors it
        # needs exist), so the block's output hook does not refire here; if it does (early stop off), it fires inside
        # backward and LayerTap skips it. Either way exactly one capture.
        assert len(outer.captured[LAYER]) == 1
        assert outer.fires[LAYER] - outer.skipped[LAYER] == 1
        if gc:
            from torch.utils.checkpoint import set_checkpoint_early_stop

            model.zero_grad(set_to_none=True)
            with set_checkpoint_early_stop(False):
                g2, outer2 = _grads(trainer, inputs, pg_weight)
            assert outer2.fires[LAYER] == 2 and outer2.skipped[LAYER] == 1 and len(outer2.captured[LAYER]) == 1
            for n in g:
                torch.testing.assert_close(g2[n], g[n], rtol=1e-5, atol=1e-7, msg=n)
        out[gc] = g
    assert out[False].keys() == out[True].keys() and len(out[False]) > 0
    assert any(v.abs().sum() > 0 for v in out[False].values())
    for n in out[False]:
        torch.testing.assert_close(out[True][n], out[False][n], rtol=1e-5, atol=1e-7, msg=n)


def test_reentrant_checkpointing_is_rejected(qwen_tok, tmp_path, monkeypatch):
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")
    trainer, env, probe, _ = build(qwen_tok, tmp_path, read_layers=(LAYER,))
    trainer.read_loss = toy_read_loss(probe)
    trainer.current_gradient_accumulation_steps = 1
    model = trainer.model
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    with pytest.raises(RuntimeError, match="reentrant"):
        trainer._compute_loss(model, _hand_batch(qwen_tok))


# ------------------------------------------------------------------------------------------------ (iii)
from transformers import TrainerCallback  # noqa: E402


class StepCounter(TrainerCallback):
    def __init__(self):
        self.steps = 0

    def on_step_end(self, args, state, control, **kw):
        self.steps += 1

    def state_dict(self):
        return {"steps": self.steps}

    def load_state_dict(self, d):
        self.steps = d["steps"]


def test_pure_read_loss_resume_matches_uninterrupted(qwen_tok, tmp_path, monkeypatch):
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")
    cfg = dict(max_steps=4, save_strategy="steps", save_steps=2, gradient_checkpointing=True,
               gradient_checkpointing_kwargs={"use_reentrant": False})

    def run(out_dir, resume=None):
        cb = StepCounter()
        trainer, env, probe, calls = build(qwen_tok, out_dir, cfg_kw=cfg, callbacks=[cb], pg_weight=0.0,
                                           read_layers=(LAYER,))
        trainer.read_loss = toy_read_loss(probe)
        trainer.crypsis_stateful = {"counter": cb, "env": env}
        init = lora_params(trainer.model)
        trainer.train(resume_from_checkpoint=resume)
        return trainer, cb, env, calls, init

    ta, cba, enva, callsa, init = run(tmp_path / "a")
    pa = lora_params(ta.model)
    assert any(not torch.equal(pa[n], init[n]) for n in pa), "read loss alone must move the adapter"
    assert cba.steps == 4 and enva.batches == 4 and len(callsa) == 4

    tb, cbb, envb, callsb, _ = run(tmp_path / "b", resume=str(tmp_path / "a" / "checkpoint-2"))
    pb = lora_params(tb.model)
    assert cbb.steps == 4 and envb.batches == 4, "callback / env state restored in place from checkpoint-2"
    assert len(callsb) == 2
    assert callsb == callsa[2:], "same prompts after resume"
    for n in pa:
        torch.testing.assert_close(pb[n], pa[n], rtol=0, atol=1e-6, msg=n)


@pytest.mark.parametrize("knobs,calls_expected,old_logps", [
    (dict(gradient_accumulation_steps=2), 2, False),                      # spg = GA = 2: one rollout per step
    (dict(gradient_accumulation_steps=1, steps_per_generation=2), 1, True),  # one rollout feeds 2 optimizer steps
    (dict(gradient_accumulation_steps=2, num_iterations=2), 1, True),     # rollout reused for 2 optimizer steps
])
def test_rollout_cadence(qwen_tok, tmp_path, monkeypatch, knobs, calls_expected, old_logps):
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")
    trainer, env, probe, calls = build(qwen_tok, tmp_path, cfg_kw=dict(max_steps=2, **knobs), pg_weight=0.0,
                                       read_layers=(LAYER,))
    trainer.read_loss = toy_read_loss(probe)
    trainer.train()
    assert len(calls) == calls_expected
    rows = trainer.args.generation_batch_size  # rows per rollout call on one process
    assert all(len(c) == rows for c in calls)
    assert ("old_per_token_logps" in trainer.last_loss_inputs) == old_logps


# ------------------------------------------------------------------------------------------------ (iv)
def test_rollout_cannot_add_rows(qwen_tok, tmp_path, monkeypatch):
    monkeypatch.setenv("TRL_EXPERIMENTAL_SILENCE", "1")

    def per_completion_reward(prompts, completions, **kw):
        return [0.0] * len(completions)

    trainer, *_ = build(qwen_tok, tmp_path, rollout_kw={"extra_rows": 1}, reward=per_completion_reward)
    with pytest.raises(ValueError, match="rewards"):
        trainer.train()
