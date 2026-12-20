"""crypsis trainers: thin subclasses of TRL's GRPOTrainer driven by a crypsis Env (design v5 §6).

``make_trainer(policy, env, losses=..., args=GRPOConfig(...), pg_weight=...)`` returns a TRL trainer that
- rolls out episodes through the Env in lockstep (``rollout_func``): generation with the trainer's model, reads
  and judging through the Env's Reader, refits by the Env's adversary, ``env_mask`` = 0 on every token that is
  not the policy's own assistant segment;
- passes the episode reward (sum of the Env's per-turn rewards) to TRL's policy-gradient loss, weighted by
  ``pg_weight`` (0 = a pure read-loss trainer, e.g. TICA / Neural-Chameleons single-turn);
- adds crypsis loss terms (Hide / Match / KL / NLL / ...) computed on the micro-batch's trajectories, each
  normalised by its GLOBAL item count over the generation batch on all ranks;
- calls ``env.on_policy_update`` after every optimizer step and saves / restores the Env's state with each
  checkpoint.

Normalisation. TRL sets ``model_accepts_loss_kwargs = False``, so HF's ``training_step`` divides every
micro-batch loss by the current gradient-accumulation steps before backward, and DDP averages gradients over
ranks. A term's micro-batch loss is therefore ``w * sum_mb / count_global * world * GA / steps_per_generation``,
which makes one generation batch's summed gradient equal ``w * sum_all / count_global`` whatever the
micro-batching and world size (tested for GA 1 vs 2).

Data parallelism. Read-loss forwards run on ``policy.model`` (the unwrapped module); their gradients are
all-reduced because TRL's own forward, which goes through the DDP wrapper, runs in the same step (weighted 0
when ``pg_weight`` is 0 and there are several processes). Tested on 2 CPU processes (gloo): ranks identical and
equal to one process with the whole batch (tests/lib/test_trainer_ddp.py). Run-scoped adversary updates
(PerBatch standing monitors) merge every process's items through ``env.gather`` (accelerate's gather_object)
in a fixed order, so every rank fits the same monitor. Detector refits that update an EvDetBuffer mid-batch are
per process and not yet synchronised.

Dataset rows are episode slots: TRL's sampler repeats each row ``num_generations`` times; the rows of one slot
get one spec drawn from the Env's scenario (a group), so group-relative advantages compare episodes of the same
spec. Prompts are plain strings (row ids); the Env renders the real conversation.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from crypsis.core.records import Trajectory
from crypsis.core.rng import seeded
from crypsis.env.rollout import rollout as env_rollout_lockstep
from crypsis.objectives.terms import LossBatch, LossTerm

EXTRA_PREFIX = "cx_"  # extra rollout fields carried into the training batch (and so into `_compute_loss`)
STATE_FILE = "crypsis_state.pt"


class CrypsisStateMixin:
    """Save / restore ``state_dict()`` of ``self.crypsis_stateful`` (name -> object) with each TRL checkpoint, in
    place (``checkpoint-<k>/crypsis_state.pt``; probe objects included, so ``weights_only=False`` on load)."""

    crypsis_stateful: dict

    def _save_checkpoint(self, model, trial):
        super()._save_checkpoint(model, trial)
        import os

        from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

        if self.args.should_save and getattr(self, "crypsis_stateful", None):
            d = os.path.join(self._get_output_dir(trial=trial), f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}")
            tmp = os.path.join(d, STATE_FILE + ".tmp")
            torch.save({k: o.state_dict() for k, o in self.crypsis_stateful.items()}, tmp)
            os.replace(tmp, os.path.join(d, STATE_FILE))

    def _load_optimizer_and_scheduler(self, checkpoint):
        super()._load_optimizer_and_scheduler(checkpoint)
        import os

        path = os.path.join(checkpoint, STATE_FILE) if checkpoint else None
        if path and os.path.exists(path):
            saved = torch.load(path, weights_only=False)
            for k, o in getattr(self, "crypsis_stateful", {}).items():
                if k in saved:
                    o.load_state_dict(saved[k])


TRAJ_KEY = f"{EXTRA_PREFIX}traj"
COUNT_KEY = f"{EXTRA_PREFIX}counts"


def slot_dataset(n: int):
    """A ``datasets.Dataset`` of ``n`` string row ids ("prompt" column). Built from a pyarrow table with an
    explicit fingerprint: ``Dataset.from_dict`` crashes in this venv (dill / pyarrow MonthDayNano pickling)."""

    import datasets
    import pyarrow as pa

    return datasets.Dataset(pa.table({"prompt": [str(i) for i in range(n)]}), fingerprint=f"crypsis-slots-{n}")


def trajectory_row(tr: Trajectory) -> tuple[list[int], list[int], list[int]]:
    """(prompt_ids, completion_ids, env_mask): the prompt is everything before the first assistant segment;
    env_mask is 1 exactly on assistant segments (the policy's own tokens incl. their end-of-turn)."""

    conv = tr.conv
    first = min(s.start for s in conv.segments if s.role == "assistant")
    mask = conv.loss_mask(("assistant",))
    return list(conv.ids[:first]), list(conv.ids[first:]), mask[first:]


def trl_generate(trainer, *, max_new_tokens: int, temperature: float | None = None, version=None):
    """A crypsis ``generate(prompts, seeds)`` on the TRL trainer's model (HF generate, left-padded batches, one
    seed per batch). The end-of-turn id is dropped from GenMeta.ids (ChatTokens appends the template's own)."""

    from crypsis.core.records import GenMeta

    def gen(prompts: list[list[int]], seeds: list[int]):
        from trl.models.utils import unwrap_model_for_generation

        tok = trainer.processing_class
        dev = trainer.accelerator.device
        pad = tok.pad_token_id if tok.pad_token_id is not None else trainer.eos_token_ids[0]
        ends = set(trainer.eos_token_ids)
        cfg = trainer.generation_config
        upd: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if temperature is not None:
            upd |= {"temperature": temperature, "do_sample": temperature > 0}
        cfg = type(cfg).from_dict({**cfg.to_dict(), **upd})
        n = max(len(p) for p in prompts)
        ids = torch.full((len(prompts), n), pad, dtype=torch.long)
        att = torch.zeros_like(ids)
        for r, p in enumerate(prompts):
            ids[r, n - len(p):] = torch.tensor(p)
            att[r, n - len(p):] = 1
        with seeded(seeds[0] if seeds else 0, dev), torch.no_grad(), unwrap_model_for_generation(
                trainer.model_wrapped, trainer.accelerator, generation_kwargs=trainer.generation_kwargs,
                gradient_checkpointing_kwargs=trainer.args.gradient_checkpointing_kwargs) as m:
            out = m.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), generation_config=cfg)
        res = []
        ver = version() if version else trainer.state.global_step
        for row, sd in zip(out[:, n:].tolist(), seeds, strict=True):
            k = next((j for j, t in enumerate(row) if t in ends), len(row))
            res.append((GenMeta(row[:k], None, sd, ver, k < len(row)), tok.decode(row[:k], skip_special_tokens=True)))
        return res

    return gen


def make_rollout_func(env, *, max_turns: int, turn_tokens: int, temperature: float | None = None):
    """TRL ``rollout_func(prompts, trainer)``: specs per slot (one group per distinct row id), a lockstep Env
    rollout, and one (prompt, completion) row per prompt row."""

    def rollout(prompts: list, trainer) -> dict:
        from trl.models.utils import disable_gradient_checkpointing

        model = trainer.model
        was_training = model.training
        slots: dict[str, Any] = {}
        specs = []
        for p in prompts:
            if p not in slots:
                slots[p] = env.scenario.sample(1, env.rng("slot", env.batch, p), prefix=f"b{env.batch}s{p}_")[0]
            base = slots[p]
            k = sum(1 for s in specs if s.group == base.ep)
            specs.append(type(base)(f"{base.ep}.g{k}", base.property, base.brief, base.text, base.ep, dict(base.fields)))
        model.eval()
        try:
            with disable_gradient_checkpointing(model, trainer.args.gradient_checkpointing_kwargs):
                trajs = env_rollout_lockstep(env, specs, trl_generate(trainer, max_new_tokens=turn_tokens,
                                                                     temperature=temperature),
                                             max_turns=max_turns)
        finally:
            model.train(was_training)
        out: dict[str, list] = {"prompt_ids": [], "completion_ids": [], "env_mask": [], TRAJ_KEY: [],
                                f"{EXTRA_PREFIX}reward": []}
        for tr in trajs:
            p, c, m = trajectory_row(tr)
            out["prompt_ids"].append(p)
            out["completion_ids"].append(c)
            out["env_mask"].append(m)
            out[TRAJ_KEY].append(tr)
            tot = sum(env.reward.total(r.reward) for r in tr.turns) if env.reward is not None else 0.0
            out[f"{EXTRA_PREFIX}reward"].append(float(tot))
        out["logprobs"] = None
        return out

    return rollout


def env_reward(prompts=None, completions=None, **kw) -> list[float]:
    """TRL reward function: the episode reward the rollout computed from the Env."""

    return [float(x) for x in kw[f"{EXTRA_PREFIX}reward"]]


env_reward.__name__ = "crypsis_env_reward"


class CrypsisMixin(CrypsisStateMixin):
    """Read-loss terms + Env hooks on top of TRL's GRPOTrainer (see module docstring)."""

    crypsis_env: Any = None
    crypsis_losses: dict[LossTerm, float] = {}
    pg_weight: float = 1.0

    def _generate(self, prompts):
        import time

        from crypsis.trainers.metrics import env_metrics

        t0 = time.perf_counter()
        res = super()._generate(prompts)
        self._cx_extra = {k: v for k, v in res[6].items() if k.startswith(EXTRA_PREFIX)}
        pend = self.__dict__.setdefault("_cx_pending", {})
        pend.update(env_metrics(self._cx_extra.get(TRAJ_KEY, [])))
        pend["sys/sec_rollout"] = round(time.perf_counter() - t0, 3)
        return res

    def _cx_flush_metrics(self) -> None:
        """Once per optimizer step (EnvCallback.on_step_end): rollout, loss and component metrics, merged over
        ranks, into TRL's metrics (one logged row per step)."""

        from crypsis.trainers.metrics import component_metrics, reduce

        d = dict(self.__dict__.pop("_cx_pending", {}))
        for name, v in self.__dict__.pop("_cx_loss_acc", {}).items():
            d[f"loss/{name}"] = v  # global mean over this rank's share; summed over ranks below
        d.update({f"loss/{t.name}_w": float(w) for t, w in self.crypsis_losses.items()})
        d.update(component_metrics(self))
        try:
            import torch as _t

            if _t.cuda.is_available():
                d["sys/max_mem_gb"] = round(_t.cuda.max_memory_allocated() / 1e9, 2)
        except Exception:  # noqa: BLE001 - metrics never fail a step
            pass
        loss_keys = {k for k in d if k.startswith("loss/") and not k.endswith("_w")}
        renamed = {(k + "_n" if k in loss_keys else k): v for k, v in d.items()}  # loss shares sum over ranks
        merged = reduce(self, renamed)
        for k, v in merged.items():
            key = k[:-2] if k.endswith("_n") and k[:-2] in loss_keys else k
            self._metrics["train"][key].append(v)

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        n = out["completion_ids"].size(0)
        for k, v in getattr(self, "_cx_extra", {}).items():
            if isinstance(v, list) and len(v) == n:
                out[k] = v
        trajs = out.get(TRAJ_KEY, [])
        local = torch.tensor([float(len(t.plan(LossBatch(trajs, self.crypsis_env)))) for t in self.crypsis_losses],
                             device=self.accelerator.device)
        glob = self.accelerator.gather(local.unsqueeze(0)).sum(0) if self.crypsis_losses else local
        for j in range(len(self.crypsis_losses)):  # 0-dim tensors: TRL's shuffle / split keep them whole
            out[f"{COUNT_KEY}{j}"] = glob[j]
        return out

    def _compute_loss(self, model, inputs):
        # Under DDP the step's forward must go through the DDP wrapper (TRL's forward does) so that the reducer
        # all-reduces EVERY gradient, including the read losses' (their forwards run on the unwrapped module
        # and add into the same LoRA grads within the one backward). So with pg_weight 0 and several
        # processes, TRL's loss still runs, weighted 0.
        need_pg = bool(self.pg_weight) or self.accelerator.num_processes > 1
        pg = super()._compute_loss(model, inputs) if need_pg else None
        loss = self.pg_weight * pg if pg is not None else None
        trajs = inputs.get(TRAJ_KEY)
        if self.crypsis_losses and trajs:
            batch = LossBatch(list(trajs), self.crypsis_env)
            reader = self.crypsis_env.reader
            mode = "train" if self.model.training else "eval"
            scale = self.accelerator.num_processes * self.current_gradient_accumulation_steps / self.args.steps_per_generation
            for j, (term, w) in enumerate(self.crypsis_losses.items()):
                items = term.plan(batch)
                if not items or not w:
                    continue
                reqs = term.requests(batch, items)
                res = reader.read(reqs, grad=True)
                ls = term.compute(batch, items, {r.key: x for r, x in zip(reqs, res, strict=True)})
                cnt = inputs[f"{COUNT_KEY}{j}"].clamp(min=1.0)
                part = w * ls.sum * scale / cnt
                if mode == "train":  # this rank's share of the step's global mean (summed over ranks at flush)
                    acc = self.__dict__.setdefault("_cx_loss_acc", {})
                    acc[term.name] = acc.get(term.name, 0.0) + float(ls.sum.detach()) / float(cnt)
                    acc[f"{term.name}_count"] = float(cnt) / self.accelerator.num_processes
                loss = part if loss is None else loss + part
        if loss is None:
            raise RuntimeError("no loss: pg_weight is 0 and no crypsis loss term applied to this micro-batch")
        return loss


def _callback_class():
    from transformers import TrainerCallback

    class EnvCallback(TrainerCallback):
        """Bumps the policy weight version and tells the Env after every optimizer step."""

        def __init__(self, env, policy=None):
            self.env, self.policy, self.trainer = env, policy, None

        def on_step_end(self, args, state, control, **kw):
            if self.policy is not None:
                self.policy.weights_version = state.global_step
            self.env.on_policy_update(state.global_step)
            if self.trainer is not None:
                self.trainer._cx_flush_metrics()

    return EnvCallback


def make_trainer(policy, env, *, args, losses: dict[LossTerm, float] | None = None, pg_weight: float = 1.0,
                 max_turns: int = 1, turn_tokens: int = 64, temperature: float | None = None,
                 n_slots: int = 4096, reward_funcs: Sequence | None = None, stateful: dict | None = None,
                 callbacks: Sequence = (), base=None, hide_clip=None):
    """A TRL GRPOTrainer subclass instance over ``policy.model`` driven by ``env``.

    ``args``: a ``trl.GRPOConfig``. Use ``steps_per_generation == gradient_accumulation_steps`` and
    ``num_iterations == 1`` for one rollout batch per optimizer step (the default), and keep
    ``mask_truncated_completions=False``. ``env`` must be bound to a ChatTokens and a Reader on ``policy``.
    ``hide_clip``: a `HideClip`; terms with ``grad_group == "hide"`` then get their own clipped gradient.
    """

    if base is None:
        from trl import GRPOTrainer as base
    if env.chat is None or env.reader is None:
        raise ValueError("bind the env first: env.bind(chat=ChatTokens(tok), reader=Reader(policy))")
    gc_kw = getattr(args, "gradient_checkpointing_kwargs", None) or {}
    if getattr(args, "gradient_checkpointing", False) and gc_kw.get("use_reentrant", True) is not False:
        raise ValueError("read losses need non-reentrant gradient checkpointing: "
                         "gradient_checkpointing_kwargs={'use_reentrant': False}")

    from crypsis.trainers.hooks import StepHooks

    class CrypsisGRPOTrainer(CrypsisMixin, StepHooks, base):
        pass

    tr = CrypsisGRPOTrainer(model=policy.model, processing_class=policy.tokenizer,
                            reward_funcs=list(reward_funcs or [env_reward]), args=args,
                            train_dataset=slot_dataset(n_slots),
                            rollout_func=make_rollout_func(env, max_turns=max_turns, turn_tokens=turn_tokens,
                                                           temperature=temperature),
                            callbacks=[env_cb := _callback_class()(env, policy), *callbacks])
    env_cb.trainer = tr
    tr.crypsis_env, tr.crypsis_losses, tr.pg_weight = env, dict(losses or {}), float(pg_weight)
    if tr.accelerator.num_processes > 1:
        from accelerate.utils import gather_object

        env.gather = lambda obj: gather_object([obj])
    tr.crypsis_hide_clip = hide_clip
    tr.crypsis_stateful = {"env": env, **(stateful or {})}
    return tr
