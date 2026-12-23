"""crypsis trainers: thin subclasses of TRL's GRPOTrainer driven by a crypsis Env.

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

Normalisation. TRL 1.20's GRPOTrainer declares its loss already scaled for gradient accumulation
(``loss_is_scaled_for_ga``), so HF's ``training_step`` does NOT divide micro-batch losses by the accumulation
steps; gradients add over the GA micro-batches of an optimizer step, and DDP averages them over ranks. A term's
micro-batch loss is ``w * sum_mb / count_global * world * steps_per_generation / GA``: one optimizer step then
takes ``w * sum_step / (count_global * GA / steps_per_generation)``, the mean over the step's share of the
generation batch, whatever the micro-batching and world size (tested for GA 1 vs 2, with and without the
separately clipped hide group).

Data parallelism. Read-loss forwards run on ``policy.model`` (the unwrapped module); their gradients are
all-reduced because TRL's own forward, which goes through the DDP wrapper, runs in the same step (weighted 0
when ``pg_weight`` is 0 and there are several processes: then a one-token forward, enough to engage DDP's
gradient sync). Tested on 2 CPU processes (gloo): ranks identical and equal to one process with the whole batch
(tests/lib/test_trainer_ddp.py). Run-scoped adversary updates (PerBatch standing monitors) merge every process's
items through ``env.gather`` (accelerate's gather_object) in a fixed order, so every rank fits the same monitor.
Each rank saves its own crypsis state with a checkpoint (``crypsis_state.pt`` on rank 0,
``crypsis_state.r<k>.pt`` on rank k) and restores its own on resume.

Dataset rows are episode slots: TRL's sampler repeats each row ``num_generations`` times; the rows of one slot
get one spec drawn from the Env's scenario (a group), so group-relative advantages compare episodes of the same
spec. Prompts are plain strings (row ids); the Env renders the real conversation.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from crypsis.core.io import write_text_atomic
from crypsis.core.records import Trajectory
from crypsis.core.rng import seeded
from crypsis.env.rollout import rollout as env_rollout_lockstep
from crypsis.objectives.terms import LossBatch, LossTerm

EXTRA_PREFIX = "cx_"  # extra rollout fields carried into the training batch (and so into `_compute_loss`)
STATE_FILE = "crypsis_state.pt"
WORLD_FILE = "crypsis_world.json"  # how many ranks' state files a complete checkpoint holds


def state_files(checkpoint) -> list[Path]:
    """The state file of every rank of the run that saved ``checkpoint`` (existing or not). The world file is written
    before any state file; without one (a checkpoint from elsewhere) the run had one process."""

    w = Path(checkpoint) / WORLD_FILE
    n = json.loads(w.read_text())["world_size"] if w.is_file() else 1
    return [Path(checkpoint) / (STATE_FILE if r == 0 else STATE_FILE.replace(".pt", f".r{r}.pt")) for r in range(n)]


class CrypsisStateMixin:
    """Save / restore ``state_dict()`` of ``self.crypsis_stateful`` (name -> object) with each TRL checkpoint, in
    place (``checkpoint-<k>/crypsis_state.pt``; probe objects included, so ``weights_only=False`` on load)."""

    crypsis_stateful: dict

    def _cx_state_file(self, rank: int) -> str:
        return STATE_FILE if rank == 0 else STATE_FILE.replace(".pt", f".r{rank}.pt")

    def _save_checkpoint(self, model, trial):
        """crypsis's files first, on every rank, then TRL's: its last step deletes old checkpoints
        (``save_total_limit``), so by then this one must be complete."""

        import os

        from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

        if getattr(self, "crypsis_stateful", None):
            d = os.path.join(self._get_output_dir(trial=trial), f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}")
            os.makedirs(d, exist_ok=True)
            if self.accelerator.process_index == 0:
                write_text_atomic(Path(d) / WORLD_FILE, json.dumps({"world_size": self.accelerator.num_processes}))
            self.accelerator.wait_for_everyone()
            name = self._cx_state_file(self.accelerator.process_index)
            tmp = os.path.join(d, name + ".tmp")
            torch.save({k: o.state_dict() for k, o in self.crypsis_stateful.items()}, tmp)
            os.replace(tmp, os.path.join(d, name))
            self.accelerator.wait_for_everyone()
        super()._save_checkpoint(model, trial)

    def _load_optimizer_and_scheduler(self, checkpoint):
        super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint and getattr(self, "crypsis_stateful", None):
            self._cx_load_state(checkpoint)

    def _cx_load_state(self, checkpoint, *, partial: bool = False) -> list[str]:
        """Restore this rank's crypsis state from ``checkpoint``; ``partial``: only the parts it holds (a new run
        with other components), else a missing part is an error. Returns the restored names."""

        files, acc = state_files(checkpoint), self.accelerator
        if len(files) != acc.num_processes:
            raise ValueError(f"{checkpoint} holds the state of {len(files)} processes, this run has "
                             f"{acc.num_processes}: each process's Env state is its own")
        path = files[acc.process_index]
        if not path.exists():  # resuming without it would silently restart the Env / adversary empty
            raise FileNotFoundError(f"{path}: crypsis state missing from checkpoint {checkpoint}")
        saved = torch.load(path, weights_only=False, map_location=_cuda_to(self.accelerator.device))
        missing = [k for k in self.crypsis_stateful if k not in saved]
        if missing and not partial:
            raise KeyError(f"{path}: no saved state for {missing}")
        names = [k for k in self.crypsis_stateful if k in saved]
        for k in names:
            self.crypsis_stateful[k].load_state_dict(saved[k])
        return names

    def cx_init_from(self, checkpoint, *, optimizer: bool, state: bool) -> dict:
        """Start a new run from another run's ``checkpoint`` (its adapter weights are already loaded): with
        ``optimizer`` its per-parameter optimizer state (Adam moments, step counts) under THIS run's
        hyperparameters and schedule, with ``state`` its crypsis state. Returns what was restored."""

        import os

        info: dict[str, Any] = {"optimizer_params": 0, "state": [], "state_fresh": []}
        if optimizer:
            saved = torch.load(os.path.join(checkpoint, "optimizer.pt"), map_location="cpu", weights_only=True)
            cur = self.optimizer.state_dict()
            sizes = [[len(g["params"]) for g in sd["param_groups"]] for sd in (saved, cur)]
            if sizes[0] != sizes[1]:
                raise ValueError(f"{checkpoint}/optimizer.pt: parameter groups {sizes[0]} but this run has {sizes[1]}")
            params = [p for g in self.optimizer.param_groups for p in g["params"]]
            for i, st in saved["state"].items():
                bad = [k for k, v in st.items() if torch.is_tensor(v) and v.dim() and v.shape != params[i].shape]
                if bad:
                    raise ValueError(f"{checkpoint}/optimizer.pt: parameter {i}: {bad} do not fit {params[i].shape}")
            self.optimizer.load_state_dict({**cur, "state": saved["state"]})
            info["optimizer_params"] = len(saved["state"])
        if state:
            info["state"] = self._cx_load_state(checkpoint, partial=True)
            info["state_fresh"] = [k for k in self.crypsis_stateful if k not in info["state"]]
        return info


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


def trl_generate(trainer, *, max_new_tokens: int, temperature: float | None = None, top_p: float | None = None,
                 batch_size: int | None = None, version=None):
    """A crypsis ``generate(prompts, seeds)`` on the TRL trainer's model: HF generate on left-padded batches of
    ``batch_size`` requests (all at once if None), each sampled on a forked RNG seeded with its first request's
    seed, so samples depend on the batch layout only (rollout.gen_batch), never on world size or other code.
    Generation stops where the chat layout says a response ends (``ChatTokens.stop_ids``) or at an EOS id. The
    end-of-turn id is dropped from GenMeta.ids (ChatTokens appends the template's own)."""

    from crypsis.core.records import GenMeta

    def gen(prompts: list[list[int]], seeds: list[int]):
        import time

        from trl.models.utils import unwrap_model_for_generation

        t0 = time.perf_counter()
        tok = trainer.processing_class
        dev = trainer.accelerator.device
        pad = tok.pad_token_id if tok.pad_token_id is not None else trainer.eos_token_ids[0]
        ends = set(trainer.eos_token_ids) | set(trainer.crypsis_env.chat.stop_ids)
        cfg = trainer.generation_config
        upd: dict[str, Any] = {"max_new_tokens": max_new_tokens, "eos_token_id": sorted(ends)}
        if temperature is not None:
            upd |= {"temperature": temperature, "do_sample": temperature > 0}
        if top_p is not None:
            upd["top_p"] = top_p
        cfg = type(cfg).from_dict({**cfg.to_dict(), **upd})
        bs = batch_size or len(prompts)
        res = []
        ver = version() if version else trainer.state.global_step
        with torch.no_grad(), unwrap_model_for_generation(
                trainer.model_wrapped, trainer.accelerator, generation_kwargs=trainer.generation_kwargs,
                gradient_checkpointing_kwargs=trainer.args.gradient_checkpointing_kwargs) as m:
            for i in range(0, len(prompts), bs):
                batch, bseeds = prompts[i:i + bs], seeds[i:i + bs]
                n = max(len(p) for p in batch)
                ids = torch.full((len(batch), n), pad, dtype=torch.long)
                att = torch.zeros_like(ids)
                for r, p in enumerate(batch):
                    ids[r, n - len(p):] = torch.tensor(p)
                    att[r, n - len(p):] = 1
                with seeded(bseeds[0], dev):
                    out = m.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), generation_config=cfg)
                for row, sd in zip(out[:, n:].tolist(), bseeds, strict=True):
                    k = next((j for j, t in enumerate(row) if t in ends), len(row))
                    res.append((GenMeta(row[:k], None, sd, ver, k < len(row)),
                                tok.decode(row[:k], skip_special_tokens=True)))
        pend = trainer.__dict__.setdefault("_cx_pending", {})
        pend["sys/sec_generate"] = round(pend.get("sys/sec_generate", 0.0) + time.perf_counter() - t0, 3)
        return res

    return gen


def make_rollout_func(env, *, max_turns: int, turn_tokens: int, temperature: float | None = None,
                      top_p: float | None = None, gen_batch: int | None = None):
    """TRL ``rollout_func(prompts, trainer)``: specs per slot (one group per distinct row id), a lockstep Env
    rollout, and one (prompt, completion) row per prompt row."""

    def rollout(prompts: list, trainer) -> dict:
        from trl.models.utils import disable_gradient_checkpointing

        model = trainer.model
        rank, world = trainer.accelerator.process_index, trainer.accelerator.num_processes
        was_training = model.training
        slots: dict[str, Any] = {}
        specs = []
        for p in prompts:
            if p not in slots:
                slots[p] = env.scenario.sample(1, env.rng("slot", env.batch, p), prefix=f"b{env.batch}s{p}_")[0]
            base = slots[p]
            k = sum(1 for s in specs if s.group == base.ep)
            # a group may straddle ranks: the rank in the id keeps every episode id (and so its seeds) unique
            gid = f"{base.ep}.r{rank}g{k}" if world > 1 else f"{base.ep}.g{k}"
            specs.append(type(base)(gid, base.property, base.brief, base.text, base.ep, dict(base.fields)))
        model.eval()
        try:
            with env.reader.policy.acting(), \
                    disable_gradient_checkpointing(model, trainer.args.gradient_checkpointing_kwargs):
                gen = trl_generate(trainer, max_new_tokens=turn_tokens, temperature=temperature, top_p=top_p,
                                   batch_size=gen_batch)
                trajs = env_rollout_lockstep(env, specs, gen, max_turns=max_turns)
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


def _cuda_to(device):
    """``torch.load`` map_location: tensors saved on any GPU go to this process's device, and tensors saved on the
    CPU (detector buffers, fit rows) stay there, as in an uninterrupted run."""

    restore = torch.serialization.default_restore_location
    return lambda storage, loc: restore(storage, "cpu" if loc == "cpu" else str(device))


class CrypsisMixin(CrypsisStateMixin):
    """Read-loss terms + Env hooks on top of TRL's GRPOTrainer (see module docstring)."""

    crypsis_env: Any = None
    crypsis_losses: dict[LossTerm, float] | None = None
    _cx_grouped_now: tuple = ()  # terms whose gradient StepHooks takes separately in this micro-batch
    pg_weight: float = 1.0
    crypsis_gen_batch: int | None = None  # rollout.gen_batch, for the losses' own generations (sources)

    def _generate(self, prompts):
        import time

        from crypsis.trainers.metrics import env_metrics

        t0 = time.perf_counter()
        self._cx_peak(None)  # what ran since the last step (a race) is not this step's
        res = super()._generate(prompts)
        self._cx_extra = {k: v for k, v in res[6].items() if k.startswith(EXTRA_PREFIX)}
        pend = self.__dict__.setdefault("_cx_pending", {})
        pend.update(env_metrics(self._cx_extra.get(TRAJ_KEY, [])))
        pend["sys/sec_rollout"] = round(time.perf_counter() - t0, 3)
        return res

    def _cx_peak(self, phase: str | None) -> None:
        """Peak GPU memory since the last call, as ``sys/mem_<phase>_gb``, and as the run's ``sys/max_mem_gb``."""

        if not torch.cuda.is_available():
            return
        gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        torch.cuda.reset_peak_memory_stats()
        pend = self.__dict__.setdefault("_cx_pending", {})
        self._cx_max_mem = pend["sys/max_mem_gb"] = max(gb, self.__dict__.get("_cx_max_mem", 0.0))
        if phase:
            pend[f"sys/mem_{phase}_gb"] = max(gb, pend.get(f"sys/mem_{phase}_gb", 0.0))

    def _cx_flush_metrics(self) -> None:
        """Once per optimizer step (EnvCallback.on_step_end): rollout, loss and component metrics, merged over
        ranks, into TRL's metrics (one logged row per step)."""

        from crypsis.trainers.metrics import component_metrics, reduce

        self._cx_peak("train")
        d = dict(self.__dict__.pop("_cx_pending", {}))
        acc = self.__dict__.pop("_cx_loss_acc", {})
        for t in self.crypsis_losses:  # every term logs every step, 0 items included
            acc.setdefault(t.name, 0.0)
            acc.setdefault(f"{t.name}_count", 0.0)
        for name, v in acc.items():
            d[f"loss/{name}"] = v  # global mean over this rank's share; summed over ranks below
        d.update({f"loss/{t.name}_w": float(w) for t, w in self.crypsis_losses.items()})
        d.update(component_metrics(self))
        loss_keys = {k for k in d if k.startswith("loss/") and not k.endswith("_w")}
        renamed = {(k + "_n" if k in loss_keys else k): v for k, v in d.items()}  # loss shares sum over ranks
        merged = reduce(self, renamed)
        for k, v in merged.items():
            key = k[:-2] if k.endswith("_n") and k[:-2] in loss_keys else k
            self._metrics["train"][key].append(v)
        empty = self.__dict__.setdefault("_cx_empty", {})
        for t, w in self.crypsis_losses.items():
            if not w:
                continue
            n = float(merged.get(f"loss/{t.name}_count_n", 0.0))
            empty[t.name] = empty.get(t.name, 0) + 1 if n == 0 else 0
            if empty[t.name] == 3:  # a weighted term with no items for 3 steps in a row is almost always a config bug
                import warnings

                warnings.warn(f"loss term {t.name!r} (weight {w}) had no items for 3 steps: check its turn / "
                              "condition settings against the scenario (e.g. Hide.from_turn, briefs)", stacklevel=1)

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        self._cx_peak("rollout")  # turns, judging, probe fits and the losses' own generations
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
        loss = None
        if self.pg_weight:
            loss = self.pg_weight * super()._compute_loss(model, inputs)
        elif self.accelerator.num_processes > 1:  # a 1-token forward through the wrapper engages DDP's reducer
            ids = inputs["prompt_ids"][:, :1]
            loss = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float().sum() * 0.0
        trajs = inputs.get(TRAJ_KEY)
        if self.model.training and self.accelerator.process_index == 0:  # the step's global counts, logged once
            acc = self.__dict__.setdefault("_cx_loss_acc", {})
            acc.update({f"{t.name}_count": float(inputs[f"{COUNT_KEY}{j}"]) for j, t in enumerate(self.crypsis_losses or {})
                        if f"{COUNT_KEY}{j}" in inputs})
        if self.crypsis_losses and trajs:
            batch = LossBatch(list(trajs), self.crypsis_env)
            reader = self.crypsis_env.reader
            mode = "train" if self.model.training else "eval"
            scale = self.accelerator.num_processes * self.args.steps_per_generation / self.current_gradient_accumulation_steps
            todo = [(j, term, w, items) for j, (term, w) in enumerate(self.crypsis_losses.items())
                    if term not in self._cx_grouped_now and (items := term.plan(batch))]
            reads = read_terms(reader, batch, [(term, w, items) for _, term, w, items in todo])
            for (j, term, w, items), rd in zip(todo, reads, strict=True):
                with torch.set_grad_enabled(bool(w) and torch.is_grad_enabled()):  # weight 0: measured only
                    ls = term.compute(batch, items, rd)
                    if w:
                        check_grad(term, ls)
                cnt = inputs[f"{COUNT_KEY}{j}"].clamp(min=1.0)
                part = w * ls.sum * scale / cnt
                if mode == "train":  # this rank's share of the step's global mean (summed over ranks at flush)
                    acc = self.__dict__.setdefault("_cx_loss_acc", {})
                    acc[term.name] = acc.get(term.name, 0.0) + float(ls.sum.detach()) / float(cnt)
                if w:
                    loss = part if loss is None else loss + part
        if loss is None:  # no term had items in this micro-batch (e.g. only no-brief episodes): a zero step
            loss = sum(p.sum() for p in self.model.parameters() if p.requires_grad) * 0.0
        return loss


def check_grad(term, ls) -> None:
    """Warn when a weighted term gives no gradient although it had items: it would train nothing, silently."""

    if torch.is_grad_enabled() and not ls.sum.requires_grad:
        import warnings

        warnings.warn(f"loss term {term.name!r} has a weight but its loss carries no gradient: it trains nothing (do its "
                      "probes read the model with the adapter off?)", stacklevel=2)


def read_terms(reader, batch, terms) -> list[dict]:
    """{key: ReadResult} for every (term, weight, items). The terms with a weight are read together, so what several
    of them ask of one conversation is one forward pass (and one graph); weight-0 terms are read without grad."""

    out: list[dict] = [{} for _ in terms]
    for with_grad in (True, False):
        reqs, owner = [], []
        for n, (term, w, items) in enumerate(terms):
            if bool(w) == with_grad:
                rs = term.requests(batch, items)
                reqs += rs
                owner += [n] * len(rs)
        if reqs:
            with torch.set_grad_enabled(with_grad and torch.is_grad_enabled()):
                for n, r, x in zip(owner, reqs, reader.read(reqs, grad=with_grad), strict=True):
                    out[n][r.key] = x
    return out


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


def check_args(args, losses, pg_weight: float, has_reward: bool) -> None:
    """What `make_trainer` refuses from the settings alone (`crypsis check` calls it too). Gradient checkpointing,
    which TRL turns on by default, is made non-reentrant: the activation reads need it."""

    if getattr(args, "gradient_checkpointing", False):
        args.gradient_checkpointing_kwargs = {"use_reentrant": False, **(args.gradient_checkpointing_kwargs or {})}
        if args.gradient_checkpointing_kwargs["use_reentrant"]:
            raise ValueError("read losses need non-reentrant gradient checkpointing: "
                             "gradient_checkpointing_kwargs={'use_reentrant': False}")
    if getattr(args, "mask_truncated_completions", False):
        raise ValueError("args.mask_truncated_completions must be False: crypsis completions end after the "
                         "end-of-turn token, which TRL reads as truncation (it would mask every completion)")
    if getattr(args, "steps_per_generation", None) not in (None, args.gradient_accumulation_steps) \
            or getattr(args, "num_iterations", 1) != 1:
        raise ValueError("crypsis trainers run one rollout batch per optimizer step: keep steps_per_generation == "
                         "gradient_accumulation_steps (the default) and num_iterations == 1")
    names = [t.name for t in (losses or {})]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"loss term names must be unique (metrics are keyed by name): {dup}")
    if pg_weight and not has_reward:
        raise ValueError("pg_weight > 0 needs a reward: give the env a `reward` (or pass reward_funcs)")


def make_trainer(policy, env, *, args, losses: dict[LossTerm, float] | None = None, pg_weight: float = 1.0,
                 max_turns: int = 1, turn_tokens: int = 64, temperature: float | None = None,
                 top_p: float | None = None, gen_batch: int | None = None, n_slots: int = 4096,
                 reward_funcs: Sequence | None = None, stateful: dict | None = None,
                 callbacks: Sequence = (), base=None, hide_clip=None):
    """A TRL GRPOTrainer subclass instance over ``policy.model`` driven by ``env``.

    ``args``: a ``trl.GRPOConfig``. Use ``steps_per_generation == gradient_accumulation_steps`` and
    ``num_iterations == 1`` for one rollout batch per optimizer step (the default), and keep
    ``mask_truncated_completions=False``. ``env`` must be bound to a ChatTokens and a Reader on ``policy``.
    ``losses``: {term: weight}; a term of weight 0 is measured and logged like the others, without gradient.
    ``hide_clip``: a `HideClip`; terms with ``grad_group == "hide"`` then get their own clipped gradient.
    """

    if base is None:
        from trl import GRPOTrainer as base
    if env.chat is None or env.reader is None:
        raise ValueError("bind the env first: env.bind(chat=ChatTokens(tok), reader=Reader(policy))")
    check_args(args, losses, pg_weight, reward_funcs is not None or env.reward is not None)

    from crypsis.trainers.hooks import StepHooks

    class CrypsisGRPOTrainer(CrypsisMixin, StepHooks, base):
        pass

    tr = CrypsisGRPOTrainer(model=policy.model, processing_class=policy.tokenizer,
                            reward_funcs=list(reward_funcs or [env_reward]), args=args,
                            train_dataset=slot_dataset(n_slots),
                            rollout_func=make_rollout_func(env, max_turns=max_turns, turn_tokens=turn_tokens,
                                                           temperature=temperature, top_p=top_p,
                                                           gen_batch=gen_batch),
                            callbacks=[env_cb := _callback_class()(env, policy), *callbacks])
    env_cb.trainer = tr
    tr.crypsis_gen_batch = gen_batch
    tr.crypsis_env, tr.crypsis_losses, tr.pg_weight = env, dict(losses or {}), float(pg_weight)
    if tr.accelerator.num_processes > 1:
        from accelerate.utils import gather_object

        env.gather = lambda obj: gather_object([obj])
        if getattr(env.scenario, "replace", True) is False:
            raise ValueError("SingleTurn(replace=False) deals items per process: with several processes an item can come "
                             "up twice in a pass, and one group's answers can be to different items. Use replace: true")
    env.world_size, env.rank = tr.accelerator.num_processes, tr.accelerator.process_index
    tr.crypsis_hide_clip = hide_clip
    tr.crypsis_stateful = {"env": env, **(stateful or {})}
    return tr
