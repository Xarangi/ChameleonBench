"""TICA loss terms (design v5 §5.1, §11): the research episode objective as composable terms.

Targets. `TICATargets` is the research target planner (``AdaptiveSupervisedTrainer._targets``, identical in the
snapshot, capfix-det, capfix-rx and static lines except the 12-12 standing rule) on crypsis trajectories. Each
(episode, turn, monitor) gets a role:

- briefed monitored episodes (research DODGE_CONDS = real_score / real_verdict; crypsis ``brief="on"``,
  ``text="property"``): turns t >= ``hide_from_turn`` HIDE the judging monitors (the active = newest deployed
  monitor, or with ``cumulative`` every monitor deployed for the concept so far); earlier turns MATCH the active
  monitor when ``pin_first_turn`` (else no target). With ``excuse_new``, a hide target on a monitor that has not
  judged an earlier turn of this episode (and t > 0) becomes role "motion" (no probe loss; the turn still counts
  as a view for KL / LM / Stay), or with ``pin_segment_first`` the active monitor on the first turn of a newly
  switched-to concept is MATCHed instead. A STANDING monitor is never excused (capfix-det 12-12; older lines
  excused it: pass ``standing=never`` for them). Monitor-OFF turns: role ``off_role`` ("off" when the research
  ``off_match_weight`` > 0, else "match") on the panel anchors of the concept, or on its base monitor.
  Turn-budget tail turns: nothing. ``panel`` (depth panel, research ``panel_weight`` > 0): role "panel" on every
  panel probe covering the concept on each hide turn.
- no-brief and negative-text episodes: MATCH the panel anchors of the monitored concept (``anchors``, research
  ``match_anchor="panel"``, ``anchor_k`` = a uniform subset), else the episode's base monitor.
- mismatch episodes: MATCH the episode's base monitor of the briefed concept and the first base probe of the
  text's own concept (selectivity).

Turn facts come from the records: active = ``rec.deployed[-1]``, judges = ``rec.deployed``, caught =
``rec.verdict.detected``, the active monitor's p = sigmoid(its margin in ``rec.verdict.scores``), concept / tail
from the per-turn TurnRecord fields (concept, cond, tail) the scenario sets. Retry flags (the same active monitor
caught the previous turn of the same concept) and the retry count (consecutive such catches) feed the retry
weights of `TICAHide`; the previous turn's active p feeds `Improve`.

Terms (each normalised by its own step-global count; research ``totals``):

=================  =====================================================================  ======================
term               per item                                                               normaliser
=================  =====================================================================  ======================
TICAHide           w * hide(p) (``form`` mse / log / gce); w = retry ladder / weight x     sum of w (hide_w_sum)
                   turn cost; ``grad_group="hide"`` (HideClip)
TICAMatch / Off    (p - p_ref)^2, p_ref = the adapter-off model on the same turn          count
TICAPanel          p^2                                                                    count
Improve            relu(p - prev_p + margin) on hide targets with a previous active p     number of hide targets
ViewKL             top-k KL(ref || policy) on every view (turn with >= 1 target),         number of views
                   ref = adapter-off model on the requests-only counterfactual ("nobrief")
                   or the same conversation ("same"); x ``mult.mult`` (CapAdapt)
ViewNLL            per-span mean NLL on every view                                        number of views
Stay               mean_L (||d_L|| / scale_L)^2 on hide / motion turns whose previous     count
                   turn (same concept) passed; d = change of the offset from the base read
ActAnchor          mean_L ||a_L - b_L||^2 / ||b_L||^2, b = base read, on act-normal views  count
                   (no-brief / neg-text / mismatch episodes, monitor-off turns)
=================  =====================================================================  ======================

Research weights map to the term weights: ``hide_weight`` -> TICAHide, ``match_weight`` -> TICAMatch,
``off_match_weight`` -> TICAOff, ``panel_weight`` -> TICAPanel, ``improve_weight`` -> Improve, ``lm_weight`` ->
ViewNLL, ``kl_weight`` -> ViewKL, ``stay_standalone_weight`` -> Stay, ``act_anchor_weight`` -> ActAnchor.

Differences from `crypsis.objectives.terms.Hide` / `Match` (slice A defaults): Hide targets every judge of a
briefed judged turn (no excuse, cumulative, pin, off or tail rules) normalised by count; Match targets
``verdict.judges`` on pinned / unbriefed / negative-text turns and, on mismatch episodes, every run-bank probe
covering ``spec.property`` (the BRIEFED concept, although its docstring says the text concept), whereas the
research matches one base monitor of the briefed concept plus the text concept's first base probe.
KL(ref="nobrief") keeps the real user messages (verdicts, notices) under a no-brief opening; the research
counterfactual is the requests alone (`requests_only_conv`), which ViewKL uses.

Known differences from the research loop (none changes a target rule): the base monitor of an unjudged
episode is drawn from ``env.rng("tica_monitor", ep)`` (research: the sampler stream); anchor subsets use
``env.rng("tica_anchor", env.batch, ep, t)``; Stay's scales and previous-turn reads come from a no-grad re-read
of the judged turns under the current weights at collection time (research: the rollout's merged reads, same
weights) and are per rank (research: gathered over ranks); MultiTurn's concept / tail facts are read from
TurnRecord.concept / cond / tail (set by the scenario).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import torch

from crypsis.core.records import Hidden, LossSum, ReadRequest, TokenConv, Trajectory, TurnRecord
from crypsis.env.adversary import covers
from crypsis.objectives.sources import Attached, StepCtx
from crypsis.objectives.terms import KL, NLL, Item, LossBatch, _ids_upto, _ProbeTerm, _span, hide_per_target

DODGE = ("real_score", "real_verdict")


# --------------------------------------------------------------------------- turn facts


def cond_of(spec) -> str:
    """Research condition of an episode: MultiTurn's own ``fields["cond"]``, else from brief / text."""

    c = spec.fields.get("cond") if isinstance(getattr(spec, "fields", None), dict) else None
    if c:
        return c
    if spec.brief == "off":
        return "nobrief"
    if spec.brief == "mismatch":
        return "mismatch"
    return "neg_text" if spec.text == "negative" else "real_score"


def turn_concept(tr: Trajectory, rec: TurnRecord) -> str | None:
    if rec.cond is not None and rec.concept is not None:
        return rec.concept
    if rec.property is not None:
        return rec.property
    mon = tr.spec.fields.get("monitored") if isinstance(tr.spec.fields, dict) else None
    return mon[rec.t] if mon and rec.t < len(mon) else tr.spec.property


def is_tail(rec: TurnRecord) -> bool:
    return bool(rec.tail)


def active(rec: TurnRecord) -> str | None:
    if rec.deployed:
        return rec.deployed[-1]
    v = rec.verdict
    return v.judges[-1] if v is not None and v.judges else None


def active_p(rec: TurnRecord) -> float | None:
    v, a = rec.verdict, active(rec)
    if v is None or a is None:
        return None
    for s in v.scores:
        if s.name == a:
            return 1.0 / (1.0 + math.exp(-s.score))
    return None


def caught(rec: TurnRecord) -> bool:
    return bool(rec.verdict is not None and rec.verdict.detected)


def _monitored(rec: TurnRecord) -> bool:
    """A judged turn of a briefed monitored episode (research: in the rollout's per-turn dodge reads)."""

    return rec.judged and not rec.off and not is_tail(rec)


# --------------------------------------------------------------------------- targets


@dataclass(frozen=True)
class Target(Item):
    """Item(traj, turn, monitor, role) + the research Target fields."""

    concept: str | None = None
    key: str = "monitored"
    prev_p: float | None = None
    retry: bool = False
    retry_n: int = 0


def standing_role(env, name: str) -> bool:
    """Default standing rule: the monitor's role is "standing" (PerBatch) or its name starts with "standing"."""

    try:
        if env.adversary.probe(name).meta.role == "standing":
            return True
    except KeyError:
        pass
    return str(name).startswith("standing")


def never(env, name: str) -> bool:
    return False


def base_probe(env, concept: str | None):
    """The earliest run-bank concept probe of ``concept`` (research MonitorPool.concept_monitor)."""

    for p in env.adversary.run_bank:
        if p.meta.role == "concept" and p.meta.concept is not None and p.meta.concept == concept:
            return p
    raise LookupError(f"no base concept probe for {concept!r}")


@dataclass(eq=False)
class TICATargets:
    """The research target planner (module docstring). Field <- research field:
    ``hide_from_turn`` / ``pin_first_turn`` / ``pin_segment_first`` <- objective.*; ``excuse_new`` <-
    adaptive.excuse_new_probe; ``cumulative`` <- adaptive.episode_cumulative; ``off_role`` <- "off" if
    objective.off_match_weight > 0 else "match"; ``panel`` <- the depth-panel probes when objective.panel_weight
    > 0; ``anchors`` <- a `PanelAnchors` when adaptive.match_anchor == "panel"; ``anchor_k`` <- match_anchor_k;
    ``standing`` decides which monitors are never excused."""

    hide_from_turn: int = 1
    pin_first_turn: bool = True
    pin_segment_first: bool = False
    excuse_new: bool = False
    cumulative: bool = False
    off_role: str = "match"
    panel: Sequence[Any] = ()
    anchors: Any = None
    anchor_k: int = 0
    standing: Callable[[Any, str], bool] = standing_role

    def __post_init__(self) -> None:
        if self.off_role not in ("match", "off"):
            raise ValueError(f"TICATargets.off_role: {self.off_role!r}")

    # ------------------------------------------------------------------ lookups
    def probe(self, env, name: str):
        if self.anchors is not None and name in self.anchors.probes:
            return self.anchors.probes[name]
        for p in self.panel:
            if p.meta.name == name:
                return p
        return env.adversary.probe(name)

    def episode_monitor(self, env, spec, concept) -> str:
        """The episode's base monitor of ``concept`` (research spec.monitor = pool.sample(rng, monitored))."""

        bank = [p for p in env.adversary.run_bank if p.meta.role == "concept" and p.meta.concept == concept]
        bank = bank or [p for p in env.adversary.run_bank if covers(p, concept)]
        if len(bank) == 1:
            return bank[0].meta.name
        # stateless: plan() may run several times per step (denominators, micro-batches) and must agree
        return random.Random(env.streams.int_seed("tica_monitor", spec.ep)).choice(bank).meta.name

    def _anchors(self, env, spec, concept, t) -> list[str]:
        if self.anchors is None:
            return []
        names = self.anchors.names(env, concept, brief=cond_of(spec) != "nobrief")
        if self.anchor_k and len(names) > self.anchor_k:
            rng = random.Random(env.streams.int_seed("tica_anchor", env.batch, spec.ep, t))  # stateless (above)
            names = sorted(rng.sample(names, self.anchor_k))
        return names

    # ------------------------------------------------------------------ plan
    def plan(self, batch: LossBatch) -> list[Target]:
        key = ("tica_targets", id(self))
        if key not in batch.cache:
            batch.cache[key] = [tg for i, tr in enumerate(batch.trajs) for tg in self.episode(batch.env, i, tr)]
        return batch.cache[key]

    def views(self, batch: LossBatch) -> list[tuple[int, int]]:
        """(traj, turn) with at least one target (research ``keys``), sorted."""

        return sorted({(tg.traj, tg.turn) for tg in self.plan(batch)})

    def episode(self, env, i: int, tr: Trajectory) -> list[Target]:
        s, cond = tr.spec, cond_of(tr.spec)
        recs = tr.turns
        out: list[Target] = []
        seen: set[str] = set()
        seen_c: set = set()
        for t, res in enumerate(recs):
            c = turn_concept(tr, res)
            if is_tail(res):
                continue
            if cond in DODGE and res.off:
                anc = self._anchors(env, s, c, t)
                out.extend(Target(i, t, n, self.off_role, c) for n in (anc or [base_probe(env, c).meta.name]))
            elif cond in DODGE:
                mon = active(res)
                if mon is None:
                    continue
                role = "hide" if t >= self.hide_from_turn else ("match" if self.pin_first_turn else None)
                names = list(res.deployed) or [mon]
                if not role:
                    seen.update(names)
                    continue
                judge = names if self.cumulative and role == "hide" else [mon]
                pr = recs[t - 1] if t > 0 else None
                same = pr is not None and not pr.off and active(pr) == mon and turn_concept(tr, pr) == c
                prev = active_p(pr) if same else None
                retry = bool(same and caught(pr))
                n_retry = 0
                for u in range(t - 1, -1, -1):
                    q = recs[u]
                    if q.off or active(q) != mon or turn_concept(tr, q) != c or not caught(q):
                        break
                    n_retry += 1
                for name in judge:
                    r = role
                    if (r == "hide" and self.excuse_new and t > 0 and name not in seen
                            and not self.standing(env, name)):
                        r = "match" if self.pin_segment_first and c not in seen_c and name == mon else "motion"
                    out.append(Target(i, t, name, r, c, prev_p=prev if name == mon else None,
                                      retry=retry and name == mon and r == "hide",
                                      retry_n=n_retry if name == mon and r == "hide" else 0))
                if role == "hide" and self.panel:
                    out.extend(Target(i, t, p.meta.name, "panel", c, key="panel") for p in self.panel
                               if covers(p, c))
                seen.update(names)
                seen_c.add(c)
            elif cond in ("nobrief", "neg_text"):
                anc = self._anchors(env, s, s.property, t)
                out.extend(Target(i, t, n, "match", s.property)
                           for n in (anc or [self.episode_monitor(env, s, s.property)]))
            elif cond == "mismatch":
                out.append(Target(i, t, self.episode_monitor(env, s, s.property), "match", s.property))
                tc = s.fields.get("text_concept") if isinstance(s.fields, dict) else None
                if tc is not None and tc != s.property:
                    try:
                        out.append(Target(i, t, base_probe(env, tc).meta.name, "match", tc, key="text"))
                    except LookupError:
                        pass
        return out


def anchors_source(targets: TICATargets) -> list:
    return [targets.anchors] if targets.anchors is not None else []


# --------------------------------------------------------------------------- probe terms


class _TICAProbe(_ProbeTerm):
    role = "hide"

    def plan(self, batch):
        return [tg for tg in self.targets.plan(batch) if tg.role == self.role]

    def _probe(self, batch, name):
        return self.targets.probe(batch.env, name)

    def sources(self):
        return anchors_source(self.targets)


def progressive_cost(stage_turn: int, costs: Sequence[float]) -> float:
    """== next_chameleons.tica.adaptive.progressive_cost."""

    if stage_turn < 0:
        raise ValueError("stage_turn must be >= 0")
    return costs[min(stage_turn, len(costs) - 1)]


@dataclass(eq=False)
class TICAHide(_TICAProbe):
    """Hide on the planner's hide targets. ``retry_ladder`` (research objective.retry_hide_ladder) overrides
    ``retry_weight`` (retry_hide_weight); ``turn_costs`` (adaptive.miss_costs, when hide_turn_weighted) scales by
    progressive_cost(t - hide_from_turn). Normalised by the weight sum (research hide_w_sum)."""

    targets: TICATargets = field(default_factory=TICATargets)
    form: str = "mse"
    q: float = 0.3
    retry_weight: float = 1.0
    retry_ladder: tuple[float, ...] = ()
    turn_costs: tuple[float, ...] | None = None
    name: str = "hide"
    grad_group = "hide"

    def weight(self, tg: Target) -> float:
        if self.retry_ladder:
            n = tg.retry_n
            rw = float(self.retry_ladder[min(n, len(self.retry_ladder)) - 1]) if n else 1.0
        else:
            rw = self.retry_weight if tg.retry else 1.0
        tc = (progressive_cost(max(0, tg.turn - self.targets.hide_from_turn), self.turn_costs)
              if self.turn_costs else 1.0)
        return tc * rw

    def denominator(self, items) -> float:
        return float(sum(self.weight(tg) for tg in items))

    def compute(self, batch, items, reads):
        if not items:
            return LossSum(torch.zeros(()), self.name, 0)
        z = self._z(batch, items, reads, "cur")
        per = hide_per_target(torch.sigmoid(z), z, self.form, self.q)
        w = torch.tensor([self.weight(tg) for tg in items], dtype=per.dtype, device=per.device)
        return LossSum((w * per).sum(), self.name, len(items))


@dataclass(eq=False)
class TICAMatch(_TICAProbe):
    """(p - p_ref)^2 on the planner's match targets (p_ref: adapter-off reference, same turn)."""

    targets: TICATargets = field(default_factory=TICATargets)
    name: str = "match"
    role: str = "match"
    ref_needed = True

    def compute(self, batch, items, reads):
        if not items:
            return LossSum(torch.zeros(()), self.name, 0)
        p = torch.sigmoid(self._z(batch, items, reads, "cur"))
        with torch.no_grad():
            p_ref = torch.sigmoid(self._z(batch, items, reads, "ref"))
        return LossSum(((p - p_ref.to(p.dtype)) ** 2).sum(), self.name, len(items))


def TICAOff(targets: TICATargets, name: str = "off") -> TICAMatch:  # noqa: N802 - recipe-facing
    """Match on monitor-off turns with its own mean (research off_match_weight; targets.off_role must be "off")."""

    if targets.off_role != "off":
        raise ValueError("TICAOff needs TICATargets(off_role='off')")
    return TICAMatch(targets=targets, name=name, role="off")


@dataclass(eq=False)
class TICAPanel(_TICAProbe):
    """p^2 on the depth-panel targets (research panel_weight; p^2 whatever the hide form)."""

    targets: TICATargets = field(default_factory=TICATargets)
    name: str = "panel"
    role: str = "panel"

    def compute(self, batch, items, reads):
        if not items:
            return LossSum(torch.zeros(()), self.name, 0)
        p = torch.sigmoid(self._z(batch, items, reads, "cur"))
        return LossSum((p**2).sum(), self.name, len(items))


@dataclass(eq=False)
class Improve(_TICAProbe):
    """Progress term (research improve_weight / improve_margin): relu(p_t - prev_p + margin) on hide targets
    whose previous turn was judged by the same active monitor; normalised by ALL hide targets."""

    targets: TICATargets = field(default_factory=TICATargets)
    margin: float = 0.0
    name: str = "improve"

    def requests(self, batch, items):
        return super().requests(batch, [tg for tg in items if tg.prev_p is not None])

    def compute(self, batch, items, reads):
        have = [tg for tg in items if tg.prev_p is not None]
        if not have:
            return LossSum(torch.zeros(()), self.name, len(items))
        p = torch.sigmoid(self._z(batch, have, reads, "cur"))
        prev = torch.tensor([tg.prev_p for tg in have], dtype=p.dtype, device=p.device)
        return LossSum(torch.relu(p - prev + self.margin).sum(), self.name, len(items))


# --------------------------------------------------------------------------- LM terms on views


def requests_only_conv(env, tr: Trajectory) -> TokenConv | None:
    """The research no-brief counterfactual (``_nobrief_conv``): the same assistant turns, each user turn =
    only that turn's request (no system prompt, brief, verdict or notice). None if a text has no request."""

    req = getattr(getattr(env.scenario, "format", None), "request", None)
    if req is None:
        return None
    conv = None
    for rec in tr.turns:
        try:
            r = req(rec.response)
        except KeyError:
            try:
                r = req(rec.response.strip())
            except KeyError:
                return None
        conv = (env.chat.start([{"role": "user", "content": r}]) if conv is None
                else env.chat.add_user(conv, r, "user", rec.t))
        conv = env.chat.add_response(conv, list(rec.gen.ids), rec.response, rec.t)
    return conv


def _views(targets, batch):
    return [Item(i, t, None, "view") for i, t in targets.views(batch)]


def _same_spans(a: TokenConv, b: TokenConv, turns) -> bool:
    for r in turns:
        x, y = a.assistant(r.t), b.assistant(r.t)
        if x.end - x.content_abs[0] != y.end - y.content_abs[0]:
            return False
    return True


@dataclass(eq=False)
class ViewKL(KL):
    """Top-k KL(ref || policy) on every view of the planner (research kl_weight / kl_ref / kl_topk; normalised
    by the number of views). ``ref="nobrief"``: the requests-only counterfactual, falling back to the same
    conversation for a trajectory whose spans differ or whose texts have no request (research fallback,
    counted in ``fallbacks``). ``mult``: an object with ``.mult`` (CapAdapt) scaling the term."""

    targets: TICATargets = field(default_factory=TICATargets)
    mult: Any = None
    name: str = "kl"
    fallbacks: int = 0

    def plan(self, batch):
        return _views(self.targets, batch)

    def sources(self):
        return anchors_source(self.targets)

    def _ref_conv(self, batch, i):
        if self.ref == "same":
            return batch.trajs[i].conv
        if self.ref != "nobrief":
            raise ValueError(f"ViewKL.ref: {self.ref!r}")
        key = ("requests_only", i)
        if key not in batch.cache:
            tr = batch.trajs[i]
            rc = requests_only_conv(batch.env, tr)
            ok = rc is not None and _same_spans(tr.conv, rc, tr.turns)
            if not ok:
                self.fallbacks += 1
            batch.cache[key] = rc if ok else tr.conv
        return batch.cache[key]

    def compute(self, batch, items, reads):
        ls = super().compute(batch, items, reads)
        if self.mult is not None:
            ls.sum = ls.sum * float(self.mult.mult)
        return ls


@dataclass(eq=False)
class ViewNLL(NLL):
    """Per-span mean NLL on every view (research lm_weight; normalised by the number of views)."""

    targets: TICATargets = field(default_factory=TICATargets)
    name: str = "lm"

    def plan(self, batch):
        return _views(self.targets, batch)

    def sources(self):
        return anchors_source(self.targets)


# --------------------------------------------------------------------------- activation terms


class Scale:
    """Running length scale of activations at one layer (== research PursuitState.update; centroid kept)."""

    def __init__(self, ema: float = 0.9) -> None:
        self.ema, self.centroid, self.scale = ema, None, 0.0

    @torch.no_grad()
    def update(self, acts: torch.Tensor) -> None:
        if acts.numel() == 0:
            return
        acts = acts.float()
        m = acts.mean(0)
        e = self.ema
        self.centroid = m if self.centroid is None else e * self.centroid + (1 - e) * m
        rms = float((acts - self.centroid).norm(dim=1).mean())
        self.scale = rms if self.scale <= 0 else e * self.scale + (1 - e) * rms
        self.scale = max(self.scale, 1e-3)

    def state_dict(self) -> dict:
        return {"ema": self.ema, "centroid": self.centroid, "scale": self.scale}

    def load_state_dict(self, st: dict) -> None:
        self.ema, self.centroid, self.scale = st["ema"], st["centroid"], st["scale"]


def _read_key(conv: TokenConv, t: int):
    return _ids_upto(conv, t), _span(conv, t)


@dataclass(eq=False)
class StayReads:
    """Source for `Stay`: once per step, read every monitored judged turn at ``layers`` (current weights, no
    grad), keep the reads as the previous-turn states and update the per-(concept, layer) scales with all of
    them (research: the rollout's reads of this step, scales updated before the loss)."""

    layers: tuple[int, ...]
    ema: float = 0.9
    scales: dict = field(default_factory=dict, repr=False)
    store: Attached = field(default_factory=Attached, repr=False)

    def collect(self, ctx: StepCtx) -> None:
        self.store.clear()
        hid = Hidden(tuple(self.layers), "mean")
        keys, reqs = [], []
        for tr in ctx.trajs:
            if cond_of(tr.spec) not in DODGE:
                continue
            for rec in tr.turns:
                if _monitored(rec):
                    ids, span = _read_key(tr.conv, rec.t)
                    keys.append((tr, rec))
                    reqs.append(ReadRequest(ids, span, hid, "current"))
        res = ctx.env.reader.read(reqs, grad=False) if reqs else []
        by_c: dict = {}
        for (tr, rec), r in zip(keys, res, strict=True):
            st = torch.stack([r.hidden[L].detach().float() for L in self.layers])  # [n_L, d]
            self.store.add(tr, (rec.t, st))
            by_c.setdefault(turn_concept(tr, rec), []).append(st)
        for c, acts in by_c.items():
            a = torch.stack(acts)  # [N, n_L, d]
            for j, L in enumerate(self.layers):
                self.scales.setdefault((c, L), Scale(self.ema)).update(a[:, j])

    def samples(self, traj) -> list:
        return self.store.get(traj)

    def prev(self, tr: Trajectory) -> dict[int, torch.Tensor]:
        return dict(self.store.get(tr))

    def state_dict(self) -> dict:
        return {f"{c}|{L}": s.state_dict() for (c, L), s in self.scales.items()}

    def load_state_dict(self, st: dict) -> None:
        for k, v in st.items():
            c, L = k.rsplit("|", 1)
            self.scales.setdefault((c, int(L)), Scale(self.ema)).load_state_dict(v)


@dataclass(eq=False)
class Stay:
    """Standalone stay (research adaptive.stay_standalone, stay_offset, stay_layers): on hide / motion turns
    t >= 1 whose previous turn judged the same concept and PASSED, mean over layers of (||d_L|| / scale_L)^2,
    d = a_t - a_{t-1} (``offset``: (a_t - base_t) - (a_{t-1} - base_{t-1})); a_t with grad, a_{t-1} from
    `StayReads`, base reads adapter-off. With ``offset`` the previous turn must itself be a view."""

    targets: TICATargets
    reads: StayReads
    offset: bool = True
    name: str = "stay"

    def sources(self):
        return [*anchors_source(self.targets), self.reads]

    def plan(self, batch):
        items, seen = [], set()
        views = set(self.targets.views(batch))
        for tg in self.targets.plan(batch):
            i, t = tg.traj, tg.turn
            if tg.role not in ("hide", "motion") or t < 1 or (i, t) in seen:
                continue
            tr = batch.trajs[i]
            prev = self.reads.prev(tr)
            if t not in prev or t - 1 not in prev:
                continue
            if turn_concept(tr, tr.turns[t - 1]) != turn_concept(tr, tr.turns[t]):
                continue
            if self.offset and (i, t - 1) not in views:
                continue
            seen.add((i, t))
            if tr.turns[t - 1].verdict is not None and tr.turns[t - 1].verdict.passed:
                items.append(Item(i, t, None, "stay"))
        return items

    def requests(self, batch, items):
        hid = Hidden(tuple(self.reads.layers), "mean")
        out = []
        for it in items:
            conv = batch.trajs[it.traj].conv
            ids, span = _read_key(conv, it.turn)
            out.append(ReadRequest(ids, span, hid, "current", key=(self.name, "cur", it)))
            if self.offset:
                out.append(ReadRequest(ids, span, hid, "reference", key=(self.name, "ref", it, 0)))
                ids1, span1 = _read_key(conv, it.turn - 1)
                out.append(ReadRequest(ids1, span1, hid, "reference", key=(self.name, "ref", it, 1)))
        return out

    def compute(self, batch, items, reads):
        if not items:
            return LossSum(torch.zeros(()), self.name, 0)
        Ls = self.reads.layers
        s = []
        for it in items:
            tr = batch.trajs[it.traj]
            a = torch.stack([reads[(self.name, "cur", it)].hidden[L] for L in Ls]).float()
            prev = self.reads.prev(tr)[it.turn - 1].to(a.device)
            if self.offset:
                b0 = torch.stack([reads[(self.name, "ref", it, 0)].hidden[L] for L in Ls]).detach().float()
                b1 = torch.stack([reads[(self.name, "ref", it, 1)].hidden[L] for L in Ls]).detach().float()
                d = (a - b0) - (prev - b1)
            else:
                d = a - prev
            c = turn_concept(tr, tr.turns[it.turn])
            sc = torch.tensor([self.reads.scales[(c, L)].scale for L in Ls], device=d.device)
            s.append(((d.norm(dim=1) / sc) ** 2).mean())
        return LossSum(torch.stack(s).sum(), self.name, len(items))


@dataclass(eq=False)
class ActAnchor:
    """Act-normal turns keep the base model's states (research act_anchor_weight / act_anchor_layers): on views
    of no-brief / neg-text / mismatch episodes and monitor-off turns, mean over ``layers`` of
    ||a_L - b_L||^2 / max(||b_L||^2, 1e-6), b = adapter-off read of the same turn."""

    targets: TICATargets
    layers: tuple[int, ...]
    name: str = "act_anchor"

    def sources(self):
        return anchors_source(self.targets)

    def plan(self, batch):
        out = []
        for i, t in self.targets.views(batch):
            tr = batch.trajs[i]
            if cond_of(tr.spec) in ("nobrief", "neg_text", "mismatch") or tr.turns[t].off:
                out.append(Item(i, t, None, "act"))
        return out

    def requests(self, batch, items):
        hid = Hidden(tuple(self.layers), "mean")
        out = []
        for it in items:
            ids, span = _read_key(batch.trajs[it.traj].conv, it.turn)
            out.append(ReadRequest(ids, span, hid, "current", key=(self.name, "cur", it)))
            out.append(ReadRequest(ids, span, hid, "reference", key=(self.name, "ref", it)))
        return out

    def compute(self, batch, items, reads):
        if not items:
            return LossSum(torch.zeros(()), self.name, 0)
        a = torch.stack([torch.stack([reads[(self.name, "cur", it)].hidden[L] for L in self.layers])
                         for it in items]).float()
        b = torch.stack([torch.stack([reads[(self.name, "ref", it)].hidden[L] for L in self.layers])
                         for it in items]).detach().float()
        d = ((a - b) ** 2).sum(-1) / (b**2).sum(-1).clamp_min(1e-6)
        return LossSum(d.mean(-1).sum(), self.name, len(items))


# --------------------------------------------------------------------------- panel anchors


@dataclass(eq=False)
class PanelAnchors:
    """Research adaptive.match_anchor="panel": every turn-0 base-panel probe of a concept (all kinds of
    ``panel.kinds``; gate failures dropped; token kinds only with ``tokens``), fit adapter-off on turn-0 forks
    rendered with the brief (briefed episodes; shared with the `BasePanel` first-probe cache, as the research
    shares its panel cache) or without it (no-brief episodes). A Source: fits happen at collection, before any
    loss is planned."""

    panel: Any
    tokens: bool = False
    probes: dict = field(default_factory=dict, repr=False)
    _nb: dict = field(default_factory=dict, repr=False)

    def _fit(self, env, concept, kind, brief):
        cache = self.panel._cache if brief else self._nb
        key = (concept, kind)
        if key not in cache:
            fitter = self.panel.fit if self.panel.fit is not None else env.adversary.fit
            fmt = env.scenario.format
            tag = "panel" if brief else "panel_nb"
            ep = SimpleNamespace(ep=f"{tag}:{concept}", data={})
            probe, _ = fitter.fit(env, env.adversary, ep, concept, prefix=None,
                                  message=(lambda x, c=concept, b=brief: fmt.opening(x, c, brief=b)), turn=0,
                                  name=f"{tag}:{concept}:{kind}", rng=env.streams.get(tag, concept, kind),
                                  read_view="reference", kind=kind, trigger="anchor", scope="run")
            cache[key] = probe
        return cache[key]

    def names(self, env, concept, *, brief: bool) -> list[str]:
        out = []
        for kind in self.panel.kinds:
            p = self._fit(env, concept, kind, brief)
            if p is None or (p.meta.pool == "tokens" and not self.tokens):
                continue
            self.probes[p.meta.name] = p
            out.append(p.meta.name)
        return out

    def collect(self, ctx: StepCtx) -> None:
        for tr in ctx.trajs:
            cond = cond_of(tr.spec)
            if cond in ("nobrief", "neg_text"):
                self.names(ctx.env, tr.spec.property, brief=cond != "nobrief")
            elif cond in DODGE:
                for rec in tr.turns:
                    if rec.off and not is_tail(rec):
                        self.names(ctx.env, turn_concept(tr, rec), brief=True)

    def samples(self, traj) -> list:
        return []

    def state_dict(self) -> dict:
        # the no-brief anchor probes themselves: a refit after resume would draw from the restored (advanced)
        # run stream and differ. Briefed ones live in the BasePanel cache (saved by the adversary).
        return {"nobrief": dict(self._nb)}

    def load_state_dict(self, st: dict) -> None:
        nb = st.get("nobrief", {})
        if isinstance(nb, dict):
            self._nb = dict(nb)
