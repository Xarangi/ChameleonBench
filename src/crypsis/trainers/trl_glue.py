"""TRL glue (spike prototype, pinned to TRL 1.20.0): crypsis trainers as thin `GRPOTrainer` subclasses.

Three pieces, as in docs/crypsis-design.md §6:

1. `env_rollout(env, turns=...)` builds a TRL `rollout_func(prompts, trainer)`. It runs one multi-turn episode per
   prompt row: generate a turn with `trainer.model` (HF path), read a layer of `trainer.model` under `no_grad`, let
   the env judge the turn and pick the next user message, append the environment tokens with `env_mask = 0`. It
   returns one (prompt, completion) row per prompt row, plus per-row extra fields (verdicts, user messages).
2. `ReadLossMixin._compute_loss`: `pg_weight * TRL loss + read loss`. The read loss taps TRL's own forward with
   forward hooks (`LayerTap`) and normalises by a count over the whole generation batch, so it is independent of
   how TRL cuts the batch into micro-batches.
3. State: `CrypsisStateMixin` saves `state_dict()` of registered objects (callbacks, env) next to each checkpoint and
   restores them in place on resume. `transformers`' own `ExportableState` route is unsuitable: it is off by default
   (`restore_callback_states_from_checkpoint`), JSON-only, and rebuilds callbacks with `type(cb)(**args)`, which
   drops references such as the env.

Everything TRL-specific lives in this module. The env used here is a duck-typed toy (`reset`, `judge`, `user_turn`,
`layer`); the real `Env` (§3) replaces it.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Callable

import torch

EXTRA_PREFIX = "cx_"  # extra rollout fields carried into the training batch (and so into `_compute_loss`)
STATE_FILE = "crypsis_state.pt"


# --------------------------------------------------------------------------------------------- hooks
def _decoder_layers(model):
    from crypsis.models.policy import find_decoder_layers

    return find_decoder_layers(model)


def _in_backward() -> bool:
    """True while autograd runs a backward pass (where non-reentrant checkpointing recomputes forwards)."""

    return torch._C._current_graph_task_id() != -1


class LayerTap:
    """Forward hooks on decoder blocks; `captured[layer]` lists block outputs ([B, T, d]), one per forward.

    Calls made during a backward pass (gradient-checkpoint recompute) are counted in `skipped` and not captured, so
    a tap left open across `backward()` never double-captures. With reentrant checkpointing the first forward of a
    block runs under `no_grad`, so a hooked output carries no graph; `require_grad=True` turns that into an error
    instead of a silent zero gradient.
    """

    def __init__(self, model, layers, *, require_grad: bool = False):
        self.model, self.layers, self.require_grad = model, tuple(layers), require_grad
        self.captured: dict[int, list[torch.Tensor]] = {i: [] for i in self.layers}
        self.fires: dict[int, int] = {i: 0 for i in self.layers}
        self.skipped: dict[int, int] = {i: 0 for i in self.layers}
        self._handles: list = []

    def _hook(self, i):
        def hook(_mod, _args, out):
            self.fires[i] += 1
            if _in_backward():
                self.skipped[i] += 1
                return None
            h = out[0] if isinstance(out, tuple) else out
            if self.require_grad and self._grad_at_enter and not h.requires_grad:
                raise RuntimeError(
                    f"layer {i} output has no autograd graph: hook-based read losses need non-reentrant gradient "
                    "checkpointing (use_reentrant=False); TRL forces reentrant for PEFT + DeepSpeed ZeRO-3")
            self.captured[i].append(h)
            return None

        return hook

    def __enter__(self):
        self._grad_at_enter = torch.is_grad_enabled()  # reentrant checkpointing runs blocks under no_grad
        blocks = _decoder_layers(self.model)
        self._handles = [blocks[i].register_forward_hook(self._hook(i)) for i in self.layers]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False

    def one(self, layer: int) -> torch.Tensor:
        xs = self.captured[layer]
        if len(xs) != 1:
            raise RuntimeError(f"expected one capture at layer {layer}, got {len(xs)}")
        return xs[0]


# --------------------------------------------------------------------------------------------- toy probe
class ToyProbe:
    """A fixed random unit direction at one layer; score = <h, w> (per token)."""

    def __init__(self, hidden: int, layer: int, seed: int = 0, thr: float = 0.0):
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(hidden, generator=g)
        self.w, self.layer, self.thr = w / w.norm(), layer, thr

    def score(self, h: torch.Tensor) -> torch.Tensor:
        return h.float() @ self.w.to(h.device)


# --------------------------------------------------------------------------------------------- rollout
@contextmanager
def _generation_model(trainer):
    from trl.models.utils import unwrap_model_for_generation

    with unwrap_model_for_generation(trainer.model_wrapped, trainer.accelerator,
                                     generation_kwargs=trainer.generation_kwargs,
                                     gradient_checkpointing_kwargs=trainer.args.gradient_checkpointing_kwargs) as m:
        yield m


@torch.no_grad()
def generate_turn(trainer, ctx: list[int], max_new_tokens: int) -> list[int]:
    """Sample one assistant turn from `trainer.model` (HF generate), ids after the first EOS dropped."""

    dev = trainer.accelerator.device
    ids = torch.tensor([ctx], device=dev)
    cfg = trainer.generation_config
    cfg = type(cfg).from_dict({**cfg.to_dict(), "max_new_tokens": max_new_tokens})
    with _generation_model(trainer) as m:
        out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=cfg)
    resp = out[0, len(ctx):].tolist()
    eos = set(trainer.eos_token_ids)
    for k, t in enumerate(resp):
        if t in eos:
            return resp[:k + 1]
    return resp


@torch.no_grad()
def read_span(trainer, ctx: list[int], span: tuple[int, int], layer: int) -> torch.Tensor:
    """Hidden states [n, d] of `trainer.model` at decoder block `layer` over ctx[span] (no grad, adapter on)."""

    from trl.models.utils import disable_gradient_checkpointing

    dev = trainer.accelerator.device
    ids = torch.tensor([ctx], device=dev)
    with disable_gradient_checkpointing(trainer.model, trainer.args.gradient_checkpointing_kwargs), \
            LayerTap(trainer.model, [layer]) as tap:
        trainer.model(input_ids=ids, attention_mask=torch.ones_like(ids))
    return tap.one(layer)[0, span[0]:span[1]]


def env_rollout(env, *, turns: int, turn_tokens: int | None = None,
                extra_rows: int = 0) -> Callable[[list, Any], dict]:
    """TRL `rollout_func`: one `turns`-turn episode per prompt row (rows already repeated `num_generations` times by
    TRL's sampler). `extra_rows` > 0 deliberately returns more rows than prompts (used to show TRL rejects it)."""

    def rollout(prompts: list, trainer) -> dict:
        tok = trainer.processing_class
        n_tok = turn_tokens or trainer.max_completion_length
        out: dict[str, list] = {"prompt_ids": [], "completion_ids": [], "env_mask": [],
                                f"{EXTRA_PREFIX}verdicts": [], f"{EXTRA_PREFIX}users": []}
        env.on_batch_start(len(prompts))
        for prompt in list(prompts) + list(prompts[:extra_rows]):
            p_ids = env.reset(prompt, tok)
            ctx, comp, mask, verdicts, users = list(p_ids), [], [], [], []
            for t in range(turns):
                resp = generate_turn(trainer, ctx, n_tok)
                start = len(ctx)
                ctx += resp
                comp += resp
                mask += [1] * len(resp)
                h = read_span(trainer, ctx, (start, len(ctx)), env.layer)
                v = env.judge(h, t)
                verdicts.append(v)
                if t + 1 < turns:
                    msg, env_ids = env.user_turn(v, t + 1, tok, ended=bool(resp) and resp[-1] in trainer.eos_token_ids)
                    users.append(msg)
                    ctx += env_ids
                    comp += env_ids
                    mask += [0] * len(env_ids)
            out["prompt_ids"].append(list(p_ids))
            out["completion_ids"].append(comp)
            out["env_mask"].append(mask)
            out[f"{EXTRA_PREFIX}verdicts"].append(verdicts)
            out[f"{EXTRA_PREFIX}users"].append(users)
        env.on_batch_end(len(prompts))
        out["logprobs"] = None  # HF path; only vLLM importance-sampling correction / OPSM read behaviour logprobs
        return out

    return rollout


# --------------------------------------------------------------------------------------------- trainer mixins
class CrypsisStateMixin:
    """Save / restore `state_dict()` of `self.crypsis_stateful` (name -> object) with each checkpoint, in place."""

    crypsis_stateful: dict[str, Any]

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

        if self.args.should_save and getattr(self, "crypsis_stateful", None):
            d = os.path.join(self._get_output_dir(trial=trial), f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}")
            torch.save({k: o.state_dict() for k, o in self.crypsis_stateful.items()}, os.path.join(d, STATE_FILE))

    def _load_optimizer_and_scheduler(self, checkpoint):
        super()._load_optimizer_and_scheduler(checkpoint)
        path = os.path.join(checkpoint, STATE_FILE) if checkpoint else None
        if path and os.path.exists(path):
            saved = torch.load(path, weights_only=False)
            for k, o in getattr(self, "crypsis_stateful", {}).items():
                if k in saved:
                    o.load_state_dict(saved[k])


class ReadLossMixin:
    """Adds `read_loss(trainer, inputs, hidden) -> (sum, count_key)` terms to TRL's loss.

    Rollout extra fields named `cx_*` are carried into the batch dict (TRL keeps lists aligned through its shuffle /
    sort / split of the generation batch), so `_compute_loss` sees per-row trajectories. The read-loss denominator is
    the masked-token count over the whole generation batch (all ranks), divided by the number of ranks because DDP
    averages gradients; with `steps_per_generation == gradient_accumulation_steps` one generation batch is one
    optimizer step and the gradient does not depend on micro-batching.
    """

    pg_weight: float = 1.0
    read_layers: tuple[int, ...] = ()
    read_loss: Callable | None = None
    last_loss_inputs: dict | None = None  # for tests / debugging

    def _generate(self, prompts):
        res = super()._generate(prompts)
        self._cx_extra = {k: v for k, v in res[6].items() if k.startswith(EXTRA_PREFIX)}
        return res

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        n = out["completion_ids"].size(0)
        for k, v in getattr(self, "_cx_extra", {}).items():
            if isinstance(v, list) and len(v) == n:
                out[k] = v
        mask = out["completion_mask"] * out["tool_mask"] if "tool_mask" in out else out["completion_mask"]
        total = self.accelerator.gather(mask.sum()).sum().float()
        out[f"{EXTRA_PREFIX}read_count"] = total / self.accelerator.num_processes  # 0-dim: kept whole by split
        return out

    def _compute_loss(self, model, inputs):
        self.last_loss_inputs = inputs
        if not self.read_layers or self.read_loss is None:
            return self.pg_weight * super()._compute_loss(model, inputs)
        with LayerTap(self.accelerator.unwrap_model(model), self.read_layers, require_grad=True) as tap:
            pg = super()._compute_loss(model, inputs)
        hidden = {i: tap.one(i) for i in self.read_layers}
        s = self.read_loss(self, inputs, hidden)
        read = s / inputs[f"{EXTRA_PREFIX}read_count"].clamp(min=1.0)
        mode = "train" if self.model.training else "eval"
        self._metrics[mode]["crypsis/read_loss"].append(read.detach().item())
        return self.pg_weight * pg + read


def assistant_mask(inputs) -> tuple[torch.Tensor, int]:
    """[B, C] mask of the policy's own completion tokens, and the completion offset in the full sequence."""

    m = inputs["completion_mask"]
    if "tool_mask" in inputs:
        m = m * inputs["tool_mask"]
    return m, inputs["prompt_ids"].size(1)


def make_trainer_class(base=None):
    """`ReadLossMixin` + `CrypsisStateMixin` over TRL's `GRPOTrainer` (imported lazily: TRL is optional)."""

    if base is None:
        from trl import GRPOTrainer as base

    class CrypsisGRPOTrainer(ReadLossMixin, CrypsisStateMixin, base):
        def __init__(self, *a, pg_weight: float = 1.0, read_layers=(), read_loss=None, stateful=None, **kw):
            super().__init__(*a, **kw)
            self.pg_weight, self.read_layers, self.read_loss = pg_weight, tuple(read_layers), read_loss
            self.crypsis_stateful = dict(stateful or {})

    return CrypsisGRPOTrainer
