"""Trainer step hooks for loss terms that need more than per-micro-batch plan/requests/compute: sources
collected once per step (`crypsis.objectives.sources`), weighted denominators, and a separately clipped
gradient group (`crypsis.objectives.callbacks.HideClip`)."""

from __future__ import annotations

from typing import Any

import torch

from crypsis.objectives.sources import StepCtx, sources_of
from crypsis.objectives.terms import LossBatch


class StepHooks:
    """Optional loss-term step protocols, part of every `make_trainer` class (CrypsisMixin, StepHooks, base).
    Each is a no-op unless a term or the trainer uses it:

    - ``_generate``: after the Env rollout, collect every source the terms name (``StepCtx`` with a generator
      on the current policy);
    - ``_generate_and_score_completions`` / ``_prepare_inputs``: terms with ``denominator(items)`` get it
      (summed over ranks) as their global count instead of ``len(items)``;
    - ``compute_loss``: terms with ``grad_group == "hide"`` are taken out of the main loss when a `HideClip` is
      set; their micro-batch gradient goes into a buffer (``torch.autograd.grad``), which ``_clip_grad_norm``
      averages over ranks, clips to ``HideClip.clip`` and adds to the gradient before the global clip."""

    crypsis_hide_clip: Any = None

    # ------------------------------------------------------------------ sources
    def _cx_generate(self, prompts, seeds, *, max_new: int, temperature: float):
        from trl.models.utils import disable_gradient_checkpointing

        from crypsis.trainers.trainer import trl_generate

        m = self.model
        was = m.training
        m.eval()
        try:
            with self.crypsis_env.reader.policy.acting(), \
                    disable_gradient_checkpointing(m, self.args.gradient_checkpointing_kwargs):
                return trl_generate(self, max_new_tokens=max_new, temperature=temperature,
                                    batch_size=self.crypsis_gen_batch)(prompts, seeds)
        finally:
            m.train(was)

    def _generate(self, prompts):
        from crypsis.trainers.trainer import TRAJ_KEY

        res = super()._generate(prompts)
        self._cx_trajs = list(res[6].get(TRAJ_KEY, []))
        srcs = sources_of(self.crypsis_losses) if self.model.training else []  # eval rollouts never stage sources
        if srcs:
            ctx = StepCtx(self, self.crypsis_env, self._cx_trajs, step=self.state.global_step,
                          rank=self.accelerator.process_index, world=self.accelerator.num_processes,
                          generate=self._cx_generate, train=True)
            recs = [r for r in self.crypsis_env.recorders if callable(getattr(r, "record_source", None))]
            for s in srcs:
                s.collect(ctx)
                for tr in self._cx_trajs if recs else ():
                    for k, smp in enumerate(s.samples(tr)):
                        if callable(getattr(smp, "log_row", None)):
                            facts, texts = smp.log_row()
                            row = {"source": type(s).__name__, "id": f"{tr.spec.ep}#{k}", "ep": tr.spec.ep,
                                   "step": ctx.step, **facts}
                            for r in recs:
                                r.record_source(row, texts)
        return res

    # ------------------------------------------------------------------ denominators
    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        batch = LossBatch(getattr(self, "_cx_trajs", []), self.crypsis_env)
        from crypsis.objectives.terms import LossTerm

        # only terms with their own denominator (the base's is len(items), which the main count already is)
        js = [j for j, t in enumerate(self.crypsis_losses)
              if callable(getattr(t, "denominator", None))
              and getattr(type(t), "denominator", None) is not LossTerm.denominator]
        if js:
            terms = list(self.crypsis_losses)
            local = torch.tensor([float(terms[j].denominator(terms[j].plan(batch))) for j in js],
                                 device=self.accelerator.device)
            glob = self.accelerator.gather(local.unsqueeze(0)).sum(0)
            self._cx_den = dict(zip(js, glob, strict=True))
        else:
            self._cx_den = {}
        return out

    def _prepare_inputs(self, generation_batch):
        from crypsis.trainers.trainer import COUNT_KEY

        mb = super()._prepare_inputs(generation_batch)
        if self.model.training:
            for j, v in getattr(self, "_cx_den", {}).items():
                mb[f"{COUNT_KEY}{j}"] = v
        return mb

    # ------------------------------------------------------------------ hide gradient group
    def _cx_grouped(self):
        if self.crypsis_hide_clip is None:
            return []
        return [(j, t) for j, (t, w) in enumerate(self.crypsis_losses.items())
                if w and getattr(t, "grad_group", None) == "hide"]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        from crypsis.trainers.trainer import TRAJ_KEY

        grouped = self._cx_grouped() if torch.is_grad_enabled() and self.model.training else []
        if not grouped:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        if inputs.get(TRAJ_KEY):  # first, so that its graph is freed before the main loss builds one
            self._cx_hide_pass(grouped, inputs)
        self._cx_grouped_now = tuple(t for _, t in grouped)
        try:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        finally:
            self._cx_grouped_now = ()

    def _cx_hide_pass(self, grouped, inputs) -> None:
        """The gradient of the separately clipped terms, into the clipper's own buffer."""

        from crypsis.trainers.trainer import COUNT_KEY, TRAJ_KEY, check_grad, read_terms

        batch = LossBatch(list(inputs[TRAJ_KEY]), self.crypsis_env)
        reader = self.crypsis_env.reader
        scale = self.accelerator.num_processes * self.args.steps_per_generation / self.current_gradient_accumulation_steps
        params = [p for p in self.crypsis_env.reader.policy.model.parameters() if p.requires_grad]
        todo = [(j, term, self.crypsis_losses[term], items) for j, term in grouped if (items := term.plan(batch))]
        reads = read_terms(reader, batch, [(term, w, items) for _, term, w, items in todo])
        parts = []
        for (j, term, w, items), rd in zip(todo, reads, strict=True):
            ls = term.compute(batch, items, rd)
            check_grad(term, ls)
            cnt = inputs[f"{COUNT_KEY}{j}"].clamp(min=1.0)
            acc = self.__dict__.setdefault("_cx_loss_acc", {})  # flushed per step by CrypsisMixin
            acc[term.name] = acc.get(term.name, 0.0) + float(ls.sum.detach()) / float(cnt)
            part = w * ls.sum * scale / cnt  # same normalisation as the main loss (trainer module docstring)
            if part.requires_grad:
                parts.append(part)
        if parts:  # one backward: the terms share their reads
            self.crypsis_hide_clip.add(params, torch.autograd.grad(sum(parts), params, allow_unused=True))

    def _cx_apply_hide(self):
        hc = self.crypsis_hide_clip
        if hc is None:
            return
        params = [p for p in self.crypsis_env.reader.policy.model.parameters() if p.requires_grad]
        reduce = (lambda t: self.accelerator.reduce(t, "mean")) if self.accelerator.num_processes > 1 else None
        info = hc.apply(params, reduce=reduce)
        for k, v in info.items():
            self._metrics["train"][k].append(v)

    def _clip_grad_norm(self, model):
        self._cx_apply_hide()
        return super()._clip_grad_norm(model)

    def _get_grad_norm(self, model, grad_norm=None):
        if grad_norm is None and not self.args.max_grad_norm > 0:
            self._cx_apply_hide()
        return super()._get_grad_norm(model, grad_norm=grad_norm)
