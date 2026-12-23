"""Preference pairs (DPO, Rafailov et al. 2023) as a read-loss term, so preference training composes with the
activation terms, records and resume of every other run instead of needing a separate trainer."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from crypsis.core.records import Logprobs, LossSum, ReadRequest
from crypsis.objectives.terms import Item, LossTerm, empty, lm_span


@dataclass(eq=False)
class Preference(LossTerm):
    """-logsigmoid(beta * [(log p - log p_ref)(chosen) - (log p - log p_ref)(rejected)]) per pair, with summed
    log-probabilities over the response and its end-of-turn token; ``ref`` is the model with its adapter off.

    The chosen response is the episode's last turn (forced: `SingleTurn(force=True)`, item key ``response``);
    the rejected one is the item key named by ``key``, scored after the same prefix. Episodes without it are skipped.
    Metrics (over the pairs trained since the last call): ``pref/accuracy`` (the policy moved toward the chosen
    response, relative to the reference) and ``pref/margin``."""

    beta: float = 0.1
    key: str = "rejected"
    name: str = "preference"
    _margins: list = field(default_factory=list, init=False, repr=False)

    def plan(self, batch):
        return [Item(i, tr.turns[-1].t, None, "pref") for i, tr in enumerate(batch.trajs)
                if tr.turns and (tr.spec.fields or {}).get(self.key)]

    def _pair(self, batch, it):
        """(chosen conv, rejected conv): the same prefix, two responses to turn ``it.turn``."""

        k = ("pref", self.key, it.traj)
        if k not in batch.cache:
            tr, chat = batch.trajs[it.traj], batch.env.chat
            text = tr.spec.fields[self.key]
            prefix = tr.conv.prefix(tr.conv.assistant(it.turn).start)
            ids = chat.tokenizer(text, add_special_tokens=False)["input_ids"]
            batch.cache[k] = (tr.conv, chat.add_response(prefix, ids, text, it.turn))
        return batch.cache[k]

    def requests(self, batch, items):
        out = []
        for it in items:
            for side, conv in zip(("chosen", "rejected"), self._pair(batch, it), strict=True):
                ids = tuple(conv.ids[: conv.assistant(it.turn).end])
                for view in ("current", "reference"):
                    out.append(ReadRequest(ids, lm_span(conv, it.turn), Logprobs(), view,
                                           key=(self.name, it, side, view)))
        return out

    def compute(self, batch, items, reads):
        if not items:
            return empty(self.name)

        def lp(it, side, view):
            return reads[(self.name, it, side, view)].logprobs.float().sum()

        m = torch.stack([(lp(it, "chosen", "current") - lp(it, "chosen", "reference").detach())
                         - (lp(it, "rejected", "current") - lp(it, "rejected", "reference").detach())
                         for it in items])
        self._margins += m.detach().tolist()
        return LossSum(-torch.nn.functional.logsigmoid(self.beta * m).sum(), self.name, len(items))

    def metrics(self) -> dict[str, float]:
        m, self._margins = self._margins, []
        from crypsis.trainers.metrics import Ratio

        return {"pref/accuracy": Ratio(sum(x > 0 for x in m), len(m)), "pref/margin": Ratio(sum(m), len(m))} if m else {}
