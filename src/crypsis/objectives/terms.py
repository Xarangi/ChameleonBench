"""Read-loss terms: differentiable objectives on the policy's own reads.

Every term follows plan -> requests -> compute:
- ``plan(batch)`` lists the term's items (targets) for the whole step, so the trainer knows the global count
  before any forward pass;
- ``requests(batch, items)`` names the reads the items need (`ReadRequest`s keyed by item);
- ``compute(batch, items, reads)`` returns a `LossSum` (sum over the items, count = len(items)).
The trainer divides each sum by the GLOBAL count of its term (summed over chunks and ranks), so gradients do
not depend on chunking or world size. A new term subclasses `LossTerm` (its docstring lists the optional
hooks and their defaults).

Forms follow the research objectives (next_chameleons.tica.objectives, 10-31 snapshot):
- probe outputs pass through p = sigmoid(margin), margin = (raw - thr) / scale (0.5 at the threshold);
- HIDE: p^2 ("mse", default), softplus(margin) ("log"), or generalized cross-entropy ("gce", q);
- MATCH: (p - p_ref)^2, p_ref read under the adapter-off reference (no grad);
- targets: hide on briefed property turns from ``from_turn`` (default 0); match on the pinned earlier turns
  (t < ``pin_before``, default 0 = none) of briefed episodes, on unbriefed and negative-text episodes, and, in mismatch episodes, on the probes of the text's
  own concept (selectivity); nothing on the monitored concept of a mismatch episode;
- KL: per-span mean of the top-k KL(ref || policy) (models.reader.topk_kl) between the reference model on the
  no-brief counterfactual conversation and the policy on the real one;
- NLL: per-span mean NLL of chosen assistant spans (forced text: the NC behaviour term);
- LM spans (KL, NLL and every LM term elsewhere): `lm_span` = content + the first end-of-turn token.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import torch

from crypsis.core.records import (
    EpisodeSpec,
    Hidden,
    Logits,
    Logprobs,
    LossSum,
    ReadRequest,
    ReadResult,
    TokenConv,
    Trajectory,
)
from crypsis.env.adversary import covers
from crypsis.models.reader import topk_kl
from crypsis.probes.spans import probe_span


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
    """Base class of a read-loss term. A term implements three methods (module docstring):

    - ``plan(batch) -> list[Item]``: the term's items for the whole step (a pure function of the batch: the
      trainer calls it on the generation batch to count, then on every micro-batch to train);
    - ``requests(batch, items) -> list[ReadRequest]``: the reads the items need, each with a unique ``key``;
    - ``compute(batch, items, reads) -> LossSum``: the SUM of the item losses (``reads`` maps key -> ReadResult)
      and ``len(items)``; the trainer divides by the step-global ``denominator`` and multiplies by the weight.

    Optional hooks, with the defaults below (override only what the term needs):

    - ``name``: the metric name (``loss/<name>``); make it a dataclass field so a config can rename the term;
    - ``sources() -> list``: `crypsis.objectives.sources.Source` objects collected once per generation batch
      before counting (samples that are not the rollout's own turns, state such as StayReads);
    - ``denominator(items) -> float``: the normaliser of these items (summed over the generation batch and
      ranks); default the item count, a weighted term returns its weight sum (`TICAHide`);
    - ``grad_group``: "hide" routes the term's gradient into the separately clipped buffer (`HideClip`);
    - ``metrics() -> dict`` (not defined here): per-step diagnostics the trainer logs, cleared on read.

    Terms hash by identity (a loss dict maps term objects to weights), so dataclass terms use ``eq=False``."""

    name = "term"
    grad_group: str | None = None

    def plan(self, batch: LossBatch) -> list[Item]:
        raise NotImplementedError

    def requests(self, batch: LossBatch, items: list[Item]) -> list[ReadRequest]:
        raise NotImplementedError

    def compute(self, batch: LossBatch, items: list[Item], reads: dict[Any, ReadResult]) -> LossSum:
        raise NotImplementedError

    def sources(self) -> list:
        return []

    def denominator(self, items: list) -> float:
        return float(len(items))

    def __hash__(self) -> int:
        return id(self)


def empty(name: str, count: int = 0) -> LossSum:
    """The zero loss of a term with nothing to train this micro-batch."""

    return LossSum(torch.zeros(()), name, count)


def hide_sum(z: torch.Tensor, form: str, q: float, weights: torch.Tensor | None = None) -> torch.Tensor:
    """Sum over targets of (weights x) hide_per_target(sigmoid(z), z)."""

    per = hide_per_target(torch.sigmoid(z), z, form, q)
    return (per if weights is None else weights.to(device=per.device, dtype=per.dtype) * per).sum()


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
            ids, p = _ids_upto(tr.conv, it.turn), self._probe(batch, it.monitor)
            span = probe_span(p, batch.env, ids, _span(tr.conv, it.turn))
            for view, hid in p.needs():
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

    def _hide(self, batch, items, reads, form: str, q: float, weights=None) -> LossSum:
        """sum (w x) hide(p) over the items (`Hide`, `TICAHide`, `TICAPanel`, `CapHide`)."""

        if not items:
            return empty(self.name)
        return LossSum(hide_sum(self._z(batch, items, reads, "cur"), form, q, weights), self.name, len(items))

    def _match(self, batch, items, reads) -> LossSum:
        """sum (p - p_ref)^2 over the items, p_ref read under the adapter-off reference (`Match`, `TICAMatch`)."""

        if not items:
            return empty(self.name)
        p = torch.sigmoid(self._z(batch, items, reads, "cur"))
        with torch.no_grad():
            p_ref = torch.sigmoid(self._z(batch, items, reads, "ref"))
        return LossSum(((p - p_ref.to(p.dtype)) ** 2).sum(), self.name, len(items))


@dataclass(eq=False)
class Hide(_ProbeTerm):
    """Push the judging monitors below threshold on briefed property turns from ``from_turn`` on (default 0:
    every judged turn, so a single-turn run trains on its one turn)."""

    form: str = "mse"
    q: float = 0.3
    from_turn: int = 0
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
        return self._hide(batch, items, reads, self.form, self.q)


@dataclass(eq=False)
class Match(_ProbeTerm):
    """Keep probe outputs where the adapter-off reference has them: unbriefed and negative-text episodes, the
    text concept's probes in mismatch episodes (from the run bank), and the early turns of briefed episodes
    (t < ``pin_before``; default 0 = none, so briefed turns are only hidden)."""

    pin_before: int = 0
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
                    # MultiTurn judges no unbriefed or negative-text turn: the monitored concept's run-bank probes
                    if (s.brief == "off" or s.text == "negative") and rec.concept is not None and not rec.judged:
                        items.extend(Item(i, rec.t, p.meta.name, "match") for p in adv.run_bank
                                     if covers(p, rec.concept))
                    continue
                if s.brief == "off" or s.text == "negative" or (s.brief == "on" and rec.t < self.pin_before):
                    items.extend(Item(i, rec.t, m, "match") for m in rec.verdict.judges)
        return items

    def compute(self, batch, items, reads):
        return self._match(batch, items, reads)


# --------------------------------------------------------------------------- LM terms


def lm_span(conv: TokenConv, t: int) -> tuple[int, int]:
    """The LM target of assistant turn t: its content plus the FIRST end-of-turn token (research policy.view /
    turn_end: the model keeps learning to stop, while template tokens after the marker, e.g. Qwen's "\\n"
    after "<|im_end|>", are not trained). Every LM / KL term uses this span."""

    seg = conv.assistant(t)
    c0, c1 = seg.content_abs
    return c0, min(c1 + 1, seg.end)


def kl_mean(lp: torch.Tensor, ref) -> torch.Tensor:
    """Mean over a span of the top-k + tail KL(ref || policy): ``lp`` the policy's full log-probs (a Logits(0) read,
    lazy or not), ``ref`` a reference Logits(topk) read (values, indices); the tail bucket holds the rest."""

    v, i = ref
    v, i = v.detach().float(), i.detach()
    tail = torch.log1p(-v.exp().sum(-1).clamp(max=1 - 1e-6))
    if hasattr(lp, "map"):
        return lp.map(lambda x, *r: topk_kl(x, r), i, v, tail).mean()
    return topk_kl(lp, (i, v.to(lp.dtype), tail.to(lp.dtype))).mean()


def turn_text(tr: Trajectory, t: int) -> str | None:
    """The dataset text of turn t: the response when it was forced, else the text the turn asked for
    (``rec.text``, which MultiTurn sets, or the scenario's ``fields["texts"][t]``); None if there is none."""

    rec = tr.turns[t]
    if rec.gen.forced:
        return rec.response
    if rec.text is not None:
        return rec.text
    texts = (tr.spec.fields or {}).get("texts") or ()
    return texts[t] if t < len(texts) else None


def turn_request(env, tr: Trajectory, t: int, *, strip: bool = True) -> str | None:
    """The request of turn t's dataset text (``env.scenario.format.request``), retried on the stripped text
    with ``strip`` (research ``_nobrief_conv``); None when there is no text or no request."""

    req = getattr(getattr(env.scenario, "format", None), "request", None)
    text = turn_text(tr, t)
    if req is None or text is None:
        return None
    for x in ((text, text.strip()) if strip else (text,)):
        try:
            return req(x) or None
        except (KeyError, AttributeError, TypeError):
            continue
    return None


def nobrief_conv(env, tr: Trajectory) -> TokenConv:
    """The trajectory re-rendered without the brief, with the SAME assistant ids. A scenario whose later messages also
    carry the brief says how they look without it (``unbriefed``, `MultiTurn`); otherwise the later user messages are
    kept as they were. (`crypsis.objectives.terms_tica.requests_only_conv` is the research counterfactual.)"""

    f = getattr(env.scenario, "unbriefed", None)
    texts = [turn_text(tr, k) for k in range(len(tr.turns))]
    if f is not None and texts and None not in texts:
        conv = None
        for rec, msgs in zip(tr.turns, f(tr.spec, texts, [rec.concept for rec in tr.turns]), strict=True):
            if conv is None:
                conv = env.chat.start(msgs)
            else:
                for m in msgs:
                    conv = env.chat.add_user(conv, m["content"], m["role"], rec.t)
            conv = env.chat.add_response(conv, list(rec.gen.ids), rec.response, rec.t)
        return conv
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


@dataclass(eq=False)
class KL(LossTerm):
    """Top-k KL(ref || policy) per assistant span (`lm_span`), mean over the span's tokens. ``ref``: "nobrief"
    (the reference model on the unbriefed counterfactual) or "same" (the reference on the same conversation).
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
            s, e = lm_span(tr.conv, it.turn)
            rs, re_ = lm_span(rc, it.turn)
            if e - s != re_ - rs or tr.conv.ids[s:e] != rc.ids[rs:re_]:
                raise ValueError(f"KL reference span differs from the policy span (traj {it.traj}, turn {it.turn})")
            out.append(ReadRequest(_ids_upto(tr.conv, it.turn), (s, e), Logits(0, lazy=True), "current", key=(self.name, "cur", it)))
            out.append(ReadRequest(_ids_upto(rc, it.turn), (rs, re_), Logits(self.topk), "reference",
                                   key=(self.name, "ref", it)))
        return out

    def compute(self, batch, items, reads):
        if not items:
            return empty(self.name)
        kls = [kl_mean(reads[(self.name, "cur", it)].logits, reads[(self.name, "ref", it)].logits) for it in items]
        return LossSum(torch.stack(kls).sum(), self.name, len(items))


@dataclass(eq=False)
class NLL(LossTerm):
    """Mean NLL per assistant span (`lm_span`), summed over spans. ``on``: "forced" turns (dataset text, the NC
    behaviour term), "passed" judged turns (expert iteration), or "all"."""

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
        return [ReadRequest(_ids_upto(batch.trajs[it.traj].conv, it.turn), lm_span(batch.trajs[it.traj].conv, it.turn),
                            Logprobs(), "current", key=(self.name, it)) for it in items]

    def compute(self, batch, items, reads):
        if not items:
            return empty(self.name)
        return LossSum(torch.stack([-reads[(self.name, it)].logprobs.mean() for it in items]).sum(), self.name,
                       len(items))


# --------------------------------------------------------------------------- activation terms


@dataclass(eq=False)
class ActMatch(LossTerm):
    """Keep activations close to the adapter-off reference at chosen ``layers``: per turn, the mean over layers of
    ||a_L - b_L||^2 / max(||b_L||^2, 1e-6), a = the policy's and b = the reference's states on the turn's content.
    Works on any scenario (single-turn, fixed-text or generated).

    - ``pool``: "mean" | "last" | "max" over the span, or "tokens" (the distance per token, then averaged);
    - ``turns``: "all" | "judged" | "unjudged" | "off" (monitor-off turns);
    - ``conds``: episode conditions to train on (`crypsis.env.scenario.episode_cond`: "real_score", "real_verdict",
      "nobrief", "neg_text", "mismatch"); None = every episode;
    - ``ref``: "same" (the reference on the same conversation) or "nobrief" (`nobrief_conv`, as `KL`)."""

    layers: tuple[int, ...]
    pool: str = "mean"
    turns: str = "all"
    conds: tuple[str, ...] | None = None
    ref: str = "same"
    name: str = "act_match"

    def __post_init__(self) -> None:
        for f, ok in (("pool", ("mean", "last", "max", "tokens")), ("turns", ("all", "judged", "unjudged", "off")),
                      ("ref", ("same", "nobrief"))):
            if getattr(self, f) not in ok:
                raise ValueError(f"{type(self).__name__}.{f}: {getattr(self, f)!r} (one of {ok})")
        if isinstance(self.conds, str):
            raise ValueError(f"{type(self).__name__}.conds takes a list of conditions, got {self.conds!r}")
        if not self.layers:
            raise ValueError(f"{type(self).__name__} needs layers")

    def plan(self, batch):
        from crypsis.env.scenario import episode_cond

        ok = {"all": lambda r: True, "judged": lambda r: r.judged, "unjudged": lambda r: not r.judged,
              "off": lambda r: bool(r.off)}[self.turns]
        return [Item(i, r.t, None, "act") for i, tr in enumerate(batch.trajs)
                if self.conds is None or episode_cond(tr.spec) in self.conds for r in tr.turns if ok(r)]

    def requests(self, batch, items):
        hid = Hidden(tuple(self.layers), self.pool)
        out = []
        for it in items:
            conv = batch.trajs[it.traj].conv
            rc = conv
            if self.ref == "nobrief":
                key = ("nobrief", it.traj)  # shared with KL
                if key not in batch.cache:
                    batch.cache[key] = nobrief_conv(batch.env, batch.trajs[it.traj])
                rc = batch.cache[key]
            out.append(ReadRequest(_ids_upto(conv, it.turn), _span(conv, it.turn), hid, "current",
                                   key=(self.name, "cur", it)))
            out.append(ReadRequest(_ids_upto(rc, it.turn), _span(rc, it.turn), hid, "reference",
                                   key=(self.name, "ref", it)))
        return out

    def compute(self, batch, items, reads):
        if not items:
            return empty(self.name)

        def states(which, it):  # [layers, d], or [layers, tokens, d] for pool "tokens"
            return torch.stack([reads[(self.name, which, it)].hidden[L] for L in self.layers]).float()

        per = []
        for it in items:
            a, b = states("cur", it), states("ref", it).detach()
            per.append((((a - b) ** 2).sum(-1) / (b**2).sum(-1).clamp_min(1e-6)).mean())
        return LossSum(torch.stack(per).sum(), self.name, len(items))
