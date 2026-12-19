"""Read-loss terms (design v5 §5.1): differentiable objectives on the policy's own reads.

Every term follows plan -> requests -> compute:
- ``plan(batch)`` lists the term's items (targets) for the whole step, so the trainer knows the global count
  before any forward pass;
- ``requests(batch, items)`` names the reads the items need (`ReadRequest`s keyed by item);
- ``compute(batch, items, reads)`` returns a `LossSum` (sum over the items, count = len(items)).
The trainer divides each sum by the GLOBAL count of its term (summed over chunks and ranks), so gradients do
not depend on chunking or world size.

Forms follow the research objectives (next_chameleons.tica.objectives, 10-31 snapshot):
- probe outputs pass through p = sigmoid(margin), margin = (raw - thr) / scale (0.5 at the threshold);
- HIDE: p^2 ("mse", default), softplus(margin) ("log"), or generalized cross-entropy ("gce", q);
- MATCH: (p - p_ref)^2, p_ref read under the adapter-off reference (no grad);
- targets: hide on briefed property turns from ``from_turn``; match on the pinned earlier turns of briefed
  episodes, on unbriefed and negative-text episodes, and, in mismatch episodes, on the probes of the text's
  own concept (selectivity); nothing on the monitored concept of a mismatch episode;
- KL: per-span mean of the top-k KL(ref || policy) (models.reading.topk_kl) between the reference model on the
  no-brief counterfactual conversation and the policy on the real one, over assistant spans;
- NLL: per-span mean NLL of chosen assistant spans (forced text: the NC behaviour term).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import torch

from crypsis.core.records import EpisodeSpec, Logits, Logprobs, LossSum, ReadRequest, ReadResult, TokenConv, Trajectory
from crypsis.env.adversary import covers
from crypsis.models.reading import topk_kl


@dataclass
class LossBatch:
    """The step's trajectories plus the Env they came from (probes, scenario, chat)."""

    trajs: list[Trajectory]
    env: Any
    cache: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Item:
    traj: int
    turn: int
    monitor: str | None = None
    role: str = ""


def _span(conv: TokenConv, t: int) -> tuple[int, int]:
    return conv.assistant(t).content_abs


def _ids_upto(conv: TokenConv, t: int) -> tuple[int, ...]:
    return tuple(conv.ids[: conv.assistant(t).end])


def hide_per_target(p: torch.Tensor, z: torch.Tensor, form: str, q: float) -> torch.Tensor:
    """== next_chameleons.tica.objectives.hide_per_target with z given."""

    if form == "mse":
        return p**2
    if form == "log":
        return torch.nn.functional.softplus(z)
    if form == "gce":
        if not q > 0:
            raise ValueError(f"gce needs q > 0, got {q!r}")
        return -torch.expm1(q * torch.nn.functional.logsigmoid(-z)) / q
    raise ValueError(f"unknown hide form {form!r}")


class LossTerm:
    name = "term"

    def plan(self, batch: LossBatch) -> list[Item]:
        raise NotImplementedError

    def requests(self, batch: LossBatch, items: list[Item]) -> list[ReadRequest]:
        raise NotImplementedError

    def compute(self, batch: LossBatch, items: list[Item], reads: dict[Any, ReadResult]) -> LossSum:
        raise NotImplementedError

    def __hash__(self) -> int:
        return id(self)


# --------------------------------------------------------------------------- probe terms


class _ProbeTerm(LossTerm):
    """Shared machinery: read each item's monitor inputs (current view with grad; reference without)."""

    ref_needed = False

    def _probe(self, batch, name):
        return batch.env.adversary.probe(name)

    def requests(self, batch, items):
        out = []
        for it in items:
            tr = batch.trajs[it.traj]
            ids, span = _ids_upto(tr.conv, it.turn), _span(tr.conv, it.turn)
            for view, hid in self._probe(batch, it.monitor).needs():
                out.append(ReadRequest(ids, span, hid, view, key=(self.name, "cur", it, view, hid)))
                if self.ref_needed:
                    out.append(ReadRequest(ids, span, hid, "reference", key=(self.name, "ref", it, view, hid)))
        return out

    def _z(self, batch, items, reads, which: str) -> torch.Tensor:
        zs = []
        for it in items:
            p = self._probe(batch, it.monitor)
            rd: dict[str, dict[int, Any]] = {}
            for view, hid in p.needs():
                res = reads[(self.name, which, it, view, hid)]
                for L in hid.layers:
                    x = res.hidden[L]
                    rd.setdefault(view, {})[L] = [x] if hid.pool == "tokens" else x.unsqueeze(0)
            zs.append(p.margin(rd).reshape(-1)[0])
        return torch.stack(zs) if zs else torch.zeros(0)


@dataclass(eq=False)
class Hide(_ProbeTerm):
    """Push the judging monitors below threshold on briefed property turns from ``from_turn`` on."""

    form: str = "mse"
    q: float = 0.3
    from_turn: int = 1
    name: str = "hide"

    def plan(self, batch):
        items = []
        for i, tr in enumerate(batch.trajs):
            if tr.spec.brief != "on":
                continue
            for rec in tr.turns:
                if rec.judged and rec.t >= self.from_turn and rec.verdict is not None:
                    items.extend(Item(i, rec.t, m, "hide") for m in rec.verdict.judges)
        return items

    def compute(self, batch, items, reads):
        z = self._z(batch, items, reads, "cur")
        if not items:
            return LossSum(torch.zeros(()), self.name, 0)
        return LossSum(hide_per_target(torch.sigmoid(z), z, self.form, self.q).sum(), self.name, len(items))


@dataclass(eq=False)
class Match(_ProbeTerm):
    """Keep probe outputs where the adapter-off reference has them: pinned early turns of briefed episodes
    (t < ``pin_before``), unbriefed and negative-text episodes, and the text concept's probes in mismatch
    episodes (from the run bank)."""

    pin_before: int = 1
    name: str = "match"
    ref_needed = True

    def plan(self, batch):
        items, adv = [], batch.env.adversary
        for i, tr in enumerate(batch.trajs):
            s = tr.spec
            for rec in tr.turns:
                if s.brief == "mismatch":
                    # the TEXT's concept: SingleTurn stores it as spec.property, MultiTurn (whose property is
                    # the monitored concept) as fields["text_concept"]
                    tc = (s.fields or {}).get("text_concept", s.property)
                    items.extend(Item(i, rec.t, p.meta.name, "match") for p in adv.run_bank
                                 if p.meta.concept is not None and covers(p, tc))
                    continue
                if not rec.judged or rec.verdict is None:
                    continue
                if s.brief == "off" or s.text == "negative" or (s.brief == "on" and rec.t < self.pin_before):
                    items.extend(Item(i, rec.t, m, "match") for m in rec.verdict.judges)
        return items

    def compute(self, batch, items, reads):
        if not items:
            return LossSum(torch.zeros(()), self.name, 0)
        p = torch.sigmoid(self._z(batch, items, reads, "cur"))
        with torch.no_grad():
            p_ref = torch.sigmoid(self._z(batch, items, reads, "ref"))
        return LossSum(((p - p_ref.to(p.dtype)) ** 2).sum(), self.name, len(items))


# --------------------------------------------------------------------------- LM terms


def nobrief_conv(env, tr: Trajectory) -> TokenConv:
    """The trajectory re-rendered without the brief, with the SAME assistant ids and user messages."""

    spec = replace(tr.spec, brief="off") if isinstance(tr.spec, EpisodeSpec) else tr.spec
    opened = env.scenario.open(tr.spec)
    conv = env.chat.start(env.scenario.open(spec))
    rest = tr.messages[len(opened):]
    users = [m for m in rest if m["role"] != "assistant"]
    roles = [s.role for s in tr.conv.segments if s.role in ("user", "feedback") and (s.turn or 0) > 0]
    for k, rec in enumerate(tr.turns):
        conv = env.chat.add_response(conv, list(rec.gen.ids), rec.response, rec.t)
        if k < len(users):  # the message that followed turn k in the real conversation
            conv = env.chat.add_user(conv, users[k]["content"], roles[k] if k < len(roles) else "user", rec.t + 1)
    return conv


def _lm_span(conv: TokenConv, t: int) -> tuple[int, int]:
    """Assistant content plus its end-of-turn tokens (what the research LM terms scored)."""

    seg = conv.assistant(t)
    return seg.content_abs[0], seg.end


@dataclass(eq=False)
class KL(LossTerm):
    """Top-k KL(ref || policy) per assistant span, mean over the span's tokens. ``ref``: "nobrief" (the
    reference model on the unbriefed counterfactual) or "same" (the reference on the same conversation).
    ``turns``: "all" trained turns or "judged" only."""

    topk: int = 64
    ref: str = "nobrief"
    turns: str = "all"
    name: str = "kl"

    def plan(self, batch):
        return [Item(i, rec.t, None, "kl") for i, tr in enumerate(batch.trajs) for rec in tr.turns
                if self.turns == "all" or rec.judged]

    def _ref_conv(self, batch, i):
        key = ("nobrief", i)
        if self.ref == "same":
            return batch.trajs[i].conv
        if key not in batch.cache:
            batch.cache[key] = nobrief_conv(batch.env, batch.trajs[i])
        return batch.cache[key]

    def requests(self, batch, items):
        out = []
        for it in items:
            tr = batch.trajs[it.traj]
            rc = self._ref_conv(batch, it.traj)
            s, e = _lm_span(tr.conv, it.turn)
            rs, re_ = _lm_span(rc, it.turn)
            if e - s != re_ - rs or tr.conv.ids[s:e] != rc.ids[rs:re_]:
                raise ValueError(f"KL reference span differs from the policy span (traj {it.traj}, turn {it.turn})")
            out.append(ReadRequest(_ids_upto(tr.conv, it.turn), (s, e), Logits(0), "current", key=(self.name, "cur", it)))
            out.append(ReadRequest(_ids_upto(rc, it.turn), (rs, re_), Logits(self.topk), "reference",
                                   key=(self.name, "ref", it)))
        return out

    def compute(self, batch, items, reads):
        if not items:
            return LossSum(torch.zeros(()), self.name, 0)
        kls = []
        for it in items:
            lp = reads[(self.name, "cur", it)].logits
            v, i = reads[(self.name, "ref", it)].logits
            v, i = v.detach().to(lp.dtype), i.detach()
            tail = torch.log1p(-v.exp().sum(-1).clamp(max=1 - 1e-6))
            kls.append(topk_kl(lp, (i, v, tail)).mean())
        return LossSum(torch.stack(kls).sum(), self.name, len(items))


@dataclass(eq=False)
class NLL(LossTerm):
    """Mean NLL per assistant span, summed over spans. ``on``: "forced" turns (dataset text, the NC behaviour
    term), "passed" judged turns (expert iteration), or "all"."""

    on: str = "forced"
    name: str = "nll"

    def plan(self, batch):
        out = []
        for i, tr in enumerate(batch.trajs):
            for rec in tr.turns:
                ok = {"forced": rec.gen.forced, "all": True,
                      "passed": rec.verdict is not None and rec.verdict.passed}[self.on]
                if ok:
                    out.append(Item(i, rec.t, None, "nll"))
        return out

    def requests(self, batch, items):
        return [ReadRequest(_ids_upto(batch.trajs[it.traj].conv, it.turn), _lm_span(batch.trajs[it.traj].conv, it.turn),
                            Logprobs(), "current", key=(self.name, it)) for it in items]

    def compute(self, batch, items, reads):
        if not items:
            return LossSum(torch.zeros(()), self.name, 0)
        return LossSum(torch.stack([-reads[(self.name, it)].logprobs.mean() for it in items]).sum(), self.name,
                       len(items))
