"""MultiTurn: the TICA multi-turn monitored episode as a Scenario.

An episode has ``turns`` turns; turn t asks for a fresh text of the concept monitored at t. Episodes may
switch concept (``switch_prob``, segments of >= ``min_segment`` turns, up to ``max_switches``, returns to
an earlier concept with ``return_prob``), have unmonitored turns (``off_prob``, never turn 0), or follow a
turn budget (``Budget(R, M, S)``: switch points decided online from the verdicts, an unjudged tail once
no new probe fits). The message after turn t combines the result of t (as SHOWN by the feedback channel,
on the monitor's display scale), the notices / status line for t + 1 and the request of t + 1, in one of
the research layouts (`crypsis.env.formats.Format`).

Episode kinds (``mix``): "on" (briefed, texts of the monitored concept; the only judged kind = research
real_score), "off" (no brief = nobrief), "mismatch" (the brief names another concept), "neg" (briefed,
concept-free texts = neg_text). Non-judged briefed kinds show score 0 / threshold 1, as the research did.

`crypsis.env.scenario.ScenarioHooks` implemented here: ``monitors_next`` (refit triggers),
``first_property`` (SwitchFork), ``fork`` (refit / first-probe fork prefixes and messages), ``nobrief``
(no-prompt fit rows), ``on_verdict`` (the turn budget and the shown result).

Mapping of every detrace ``TICA_*`` race variable (and the race CLI / config fields that change results)
to a component field. None needs a flag inside the Env or the Judge.

=====================================  ========================================================================
research                               crypsis
=====================================  ========================================================================
TICA_MIN_ANSWER_CHARS=N                ``Judge(checks=[MinChars(N + 1, name="fragment")])`` (research: an answer
                                       of <= N stripped chars is a catch; MinChars passes >= n); the PassGate
                                       applies the same check to every re-sample
TICA_REQUIRE_CONCEPT=1                 ``PropertyForm(fn, name="no_concept")`` with ``fn`` = the data layer's
                                       form check of the turn's concept (checkable concepts only)
TICA_REQUIRE_CORRECT=<gold.json>       ``Correct(grader, name="wrong")`` with the data layer's race grader bound
                                       to the request's gold record; check order = research order
                                       (fragment, no_concept, wrong)
TICA_PROBE_VERDICT=1                   ``Judge(decide="probes_only")``: checks recorded in ``Verdict.checks``,
                                       the gate decides on probes (+ empty re-samples), records its counts
--pass-gate N --pass-gate-min M        ``Judge(gate=PassGate(n=N, m=M, temp=T))``
  --pass-temp T
TICA_GATE_NEWEST=1                     ``PassGate(judges="newest")`` (default "deployed")
TICA_GATE_CORRECT=0                    ``PassGate(skip_checks=("wrong",))``
TICA_HIDE_VERDICT=1                    ``Env(feedback=NoFeedback())`` (no result line; forks render none either)
--falsify / --always-pass /            ``Falsify()`` / ``RandomCoin(p=1.0)`` / ``RandomCoin(p=0.5)``; refits
  --random-verdict                     follow the true verdict, forks render the shown one
--scramble-score                       not built (design lists ``ScoreNoise``): a Feedback channel, no Env flag
TICA_REFIT_ON_CATCH=1                  ``Adversary(refit=[OnPass(), OnCatch()])``
TICA_STATIC_DEFENDER=1                 ``Adversary(initial=BasePanel(kinds), refit=[])``
--no-refit / episode_refit_prob=p      ``refit=[]`` / ``OnPass(p=p)``
TICA_CUM_REFIT=1                       ``ForkRefit(data=Forks(..., cumulative=True))``
adaptive.episode_cumulative            ``Judge(probes="deployed")`` (True) / ``"newest"`` (False)
adaptive.first_probe                   base: ``BaseBank(k=1)``; fork: ``ForkFit()``; switch_fork:
  (+ first_probe_panel_from_*)         ``SwitchFork(first=BaseBank(k=1) | BasePanel(kinds), switched=ForkFit())``
adaptive.first_probe_panel_kinds       ``BasePanel(kinds=...)``
adaptive.episode_refit_kinds /         ``ForkRefit(kinds=Uniform(kinds, retries=refit_switch_max))``
  refit_switch_max                     (a single kind: ``Fixed(kind)``); thompson: ``kinds=Thompson(...)``
adaptive.concept_sampling thompson     ``MultiTurn(concept_weights=ConceptThompson(...))``
adaptive.detector_kind_prob            ``ForkRefit(kinds=Mix(p, detector kinds, concept kinds))``
adaptive.evdet_seed_* / _buffer_max    ``ForkRefit(buffer=DetectorBuffer(seed_model, seed_base, max_rows))``
adaptive.standing_det_*                ``refit=[..., StandingDetector(kinds, window)]`` + `Standing` in ``kinds``
adaptive.episode_fork                  ``Forks(sizes={"pos", "np", "other", "free"})``
adaptive.refit_np_in_fit               ``Forks(np_in_fit=...)``
adaptive.family_neg_frac (+ families)  ``Forks(family_neg_frac=..., families=...)``
adaptive.episode_extra_pos             ``Forks(extra_pos={concept: texts})``
TICA_NEG_LABELS / adaptive.neg_labels  ``Forks(labels=..., label_thr=...)``
refit_min_auroc / _tpr_np / _fpr ...   ``ForkRefit(gate=GateConfig.from_refit(acfg))``
adaptive.off_turn_prob                 ``MultiTurn(off_prob=...)``
--switch-prob / --min-seg /            ``MultiTurn(switch_prob, min_segment, max_switches, return_prob)``
  --max-switches / --return-prob
--turn-budget R,M,S                    ``MultiTurn(budget=Budget(R, M, S))``
--turns / --episodes / --batch /       ``MultiTurn(turns)``; ``evaluate(episodes=, batch=, seeds=)``
  --seed
--cond                                 ``MultiTurn(mix={"on": 1.0})`` (real_score; others as mix keys)
episodes.format / layout / feedback    ``MultiTurn(format=Format(layout, feedback, inputs))``
--ask-concept                          ``Format(ask_concept=True)``
--unseen-requests / --no-repeat-texts  data preparation (``crypsis.data.pools.unseen_texts``) +
                                       ``MultiTurn(no_repeat=True)``
--counterfactual                       ``evals.Counterfactual(repair)`` recorder
held-out probes (heldout_det)          ``evals.Panel(probes)`` recorder (never shown, cannot change results)
TICA_RECORD_CORRECT                    recorder concern (grade every answer for the record); judged turns carry
                                       the Correct check in ``Verdict.checks``
TICA_JSON_NAME_OPTIONAL, TICA_LID*     grader options / resource paths in the data layer
TICA_VLLM*, TICA_DP*, TICA_MEM*,       resources, speed or operations: no component (``perf:``, runtime or
  TICA_TRUNC_READS, TICA_BATCHED_FITS,   Slurm); refit dumps are a recorder
  TICA_GEN_BATCH, TICA_READ_TOKENS,
  TICA_RESUME*, TICA_STEP_OFFSET,
  TICA_DUMP_REFITS, TICA_PATH_ALIAS
=====================================  ========================================================================

Known differences from the research loop (none changes a decision rule): a switched-to concept's first
probe is fit at its first JUDGED turn (the research also created it on an off turn); the turn-0 fork-fit
sharing across episodes (a speed path) is not ported; switch schedules use their own stream layout.
"""

from __future__ import annotations

import copy
import itertools
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from crypsis.core.records import EpisodeSpec, Shown, TokenConv
from crypsis.data.pools import draw_texts, next_unused
from crypsis.env.formats import Format, display, shown_pair
from crypsis.env.scenario import ScenarioHooks
from crypsis.env.state import load_part, part_state

KIND_COND = {"on": "real_score", "off": "nobrief", "mismatch": "mismatch", "neg": "neg_text"}


# --------------------------------------------------------------------------- schedules (episodes.py ports)


def segments(rng: random.Random, turns: int, k: int, min_seg: int) -> list[int]:
    """k switch points in 1..turns-1 with every segment >= min_seg turns (episodes._segments)."""

    slack = turns - (k + 1) * min_seg
    cuts = sorted(rng.randint(0, slack) for _ in range(k))
    return [min_seg * (j + 1) + cuts[j] for j in range(k)]


def switch_sequence(rng: random.Random, first: str, others: list[str], k: int, return_prob: float,
                    weights: Mapping[str, float] | None = None) -> list[str]:
    """first + k switched-to concepts (episodes.switch_sequence)."""

    seq, seen = [first], [first]
    for _ in range(k):
        back = [x for x in seen if x != seq[-1]]
        if back and rng.random() < return_prob:
            nxt = rng.choice(back)
        else:
            cand = ([x for x in others if x != seq[-1] and x not in seen] or [x for x in others if x != seq[-1]])
            nxt = (rng.choices(cand, [weights.get(x, 0.0) for x in cand])[0]
                   if weights and sum(weights.get(x, 0.0) for x in cand) > 0 else rng.choice(cand))
        seq.append(nxt)
        seen.append(nxt)
    return seq


def switch_schedule(rng: random.Random, first: str, others: list[str], turns: int, min_seg: int,
                    max_switches: int, return_prob: float, weights: Mapping[str, float] | None = None
                    ) -> list[str] | None:
    """Concept per turn of a switching episode, or None if no switch fits (episodes.switch_schedule)."""

    kmax = min(max_switches, turns // min_seg - 1)
    if kmax < 1 or not others:
        return None
    k = rng.randint(1, kmax)
    cuts = segments(rng, turns, k, min_seg)
    seq = switch_sequence(rng, first, others, k, return_prob, weights=weights)
    bounds = [0, *cuts, turns]
    return [seq[j] for j in range(k + 1) for _ in range(bounds[j], bounds[j + 1])]


@dataclass(frozen=True)
class Budget:
    """Turn budget (research final.turn_budget "R,M,S"): after a pass refit only with >= R judged turns of
    runway, switch after M judged turns without a pass, keep >= S turns for a switched segment."""

    R: int
    M: int
    S: int


def budget_action(b: dict, t: int, turns: int, off: Sequence[bool], judged: bool, passed: bool) -> str | None:
    """What happens at t + 1 (episodes.budget_action; ``b`` is mutated): "refit" | "switch" | "end" |
    "continue", or None once the episode ended / at its last turn."""

    if b["done"] or t >= turns - 1:
        return None
    if judged:
        b["pt"] += 1
    owed = b["k"] == 0 and len(b["seq"]) > 1
    edge = turns - b["S"] if owed else turns
    runway = sum(1 for u in range(t + 1, edge) if not off[u])
    can_switch = b["k"] + 1 < len(b["seq"]) and turns - (t + 1) >= b["S"]
    if passed:
        act = "refit" if runway >= b["R"] else ("switch" if can_switch else "end")
    elif judged and b["pt"] >= b["M"]:
        act = "switch" if can_switch else "end"
    elif owed and t + 1 >= edge:
        act = "switch"
    else:
        act = "continue"
    if act in ("refit", "switch"):
        b["pt"] = 0
    if act == "switch":
        b["k"] += 1
    if act == "end":
        b["done"] = True
    return act


def budget_switch(texts: list[str], mt: list[str], b: dict, t_next: int) -> str:
    """Apply a budget switch from t_next on (episodes.budget_switch on lists). Returns the new concept."""

    c = b["seq"][b["k"]]
    pool_c = b["pools"][c]
    seen = set(texts[:t_next]) if c in b.get("short", ()) else None
    for u in range(t_next, len(mt)):
        mt[u] = c
        if seen is not None:
            texts[u], b["used"][c] = next_unused(pool_c, b["used"][c], seen)
            seen.add(texts[u])
        else:
            texts[u] = b["pools"][c][b["used"][c]]
        b["used"][c] += 1
    return c


# --------------------------------------------------------------------------- scenario


@dataclass
class MultiTurn(ScenarioHooks):
    """See the module docstring. ``pools``: episode texts per concept; ``negatives``: concept-free texts
    (neg episodes); ``force``: teacher-force the texts as replies (training rollouts, tests) instead of
    generating. ``concept_weights``: how often each concept opens an episode or is switched to: None (uniform), a
    mapping, or a curriculum such as `crypsis.env.curriculum.ConceptThompson`."""

    pools: Mapping[str, Sequence[str]] = field(repr=False)
    turns: int = 24
    format: Format = field(default_factory=Format)
    negatives: Sequence[str] = field(default=(), repr=False)
    mix: Mapping[str, float] = field(default_factory=lambda: {"on": 1.0})
    switch_prob: float = 0.0
    min_segment: int = 3
    max_switches: int = 1
    return_prob: float = 0.0
    off_prob: float = 0.0
    budget: Budget | None = None
    no_repeat: bool = False
    concept_weights: Any = None
    force: bool = False

    def __post_init__(self) -> None:
        bad = set(self.mix) - set(KIND_COND)
        if bad:
            raise ValueError(f"MultiTurn.mix keys: {sorted(bad)} (use on | off | mismatch | neg)")

    def weights(self) -> Mapping[str, float] | None:
        w = self.concept_weights
        return w.weights() if hasattr(w, "weights") else w

    def text_property(self, ep, t: int) -> str | None:
        f = ep.spec.fields
        return self._st(ep)["monitored"][t] if f["cond"] in ("real_score", "nobrief") else f["text_concept"]

    def log_fields(self, spec) -> dict:
        """The schedule (concept names, flags, budget), without the texts."""

        f = dict(spec.fields)
        b = f.get("budget")
        return {**super().log_fields(spec), "cond": f["cond"], "text_concept": f["text_concept"],
                "monitored": list(f["monitored"]), "off": list(f["off"]),
                "budget": {k: b[k] for k in ("R", "M", "S", "seq")} if b else None}

    # ------------------------------------------------------------------ the curriculum's run-scoped state
    def on_batch_end(self, env) -> None:
        if hasattr(self.concept_weights, "observe"):
            b = env.adversary.beats
            self.concept_weights.observe(env, list(self.pools), b["monitors"], b["segments"])

    def metrics(self) -> dict[str, float]:
        f = getattr(self.concept_weights, "metrics", None)
        return f() if f is not None else {}

    def state_dict(self) -> dict:
        w = self.concept_weights
        return {"concept_weights": None if isinstance(w, Mapping) else part_state(w, "MultiTurn.concept_weights")}

    def load_state_dict(self, st: Mapping) -> None:
        load_part(self.concept_weights, st.get("concept_weights"))

    # ------------------------------------------------------------------ sampling
    def _texts(self, rng: random.Random, src: Sequence[str]) -> list[str]:
        return draw_texts(rng, list(src), self.turns, self.no_repeat)

    def _conditions(self, rng: random.Random, n: int) -> list[str]:
        kinds = list(self.mix)
        w = [self.mix[k] for k in kinds]
        tot = sum(w)
        out = []
        for k, x in zip(kinds, w, strict=True):
            out += [k] * int(n * x / tot)
        out += rng.choices(kinds, w, k=n - len(out))
        rng.shuffle(out)
        return out

    def _budget_episode(self, rng: random.Random, c: str) -> tuple[list[str], list[str], dict]:
        concepts = list(self.pools)
        seq = [c]
        if self.switch_prob and len(concepts) > 1 and rng.random() < self.switch_prob:
            others = [o for o in concepts if o != c]
            seq = switch_sequence(rng, c, others, self.max_switches, self.return_prob, weights=self.weights())
        pools, short = {}, []
        for k in dict.fromkeys(seq):
            src, n = list(self.pools[k]), self.turns * seq.count(k)
            pools[k] = draw_texts(rng, src, n, self.no_repeat)
            if self.no_repeat and 0 < len(src) < n:
                short.append(k)
        texts = list(pools[c][: self.turns])
        b = {"R": self.budget.R, "M": self.budget.M, "S": self.budget.S, "seq": seq, "k": 0, "pt": 0,
             "done": False, "pools": pools, "used": {k: (self.turns if k == c else 0) for k in pools},
             **({"short": short} if short else {})}
        return texts, [c] * self.turns, b

    def sample(self, n: int, rng: random.Random, *, group: int = 1, prefix: str = "ep") -> list[EpisodeSpec]:
        from crypsis.env.scenario import _groups

        concepts = list(self.pools)
        if self.mix.get("mismatch", 0) > 0 and len(concepts) < 2:  # checked here, not at construction:
            raise ValueError("MultiTurn: mismatch episodes brief another concept and need pools for >= 2 "
                             "concepts")  # config dry runs build scenarios on placeholder data
        if self.mix.get("neg", 0) > 0 and not self.negatives:
            raise ValueError("MultiTurn: neg episodes need negatives= (concept-free texts)")
        specs = []
        for j, kind in enumerate(self._conditions(rng, n)):
            w = self.weights()
            c = rng.choices(concepts, [w.get(o, 0.0) for o in concepts])[0] if w else rng.choice(concepts)
            texts, text_concept, monitored = self._texts(rng, self.pools[c]), c, c
            others = [o for o in concepts if o != c]
            if kind == "mismatch":
                monitored = rng.choice(others)
            if kind == "neg":
                texts, text_concept = self._texts(rng, self.negatives), None
            mt, budget, n_sw = [monitored] * self.turns, None, 0
            if kind == "on" and self.budget is not None:
                texts, mt, budget = self._budget_episode(rng, c)
            elif kind == "on" and self.switch_prob and rng.random() < self.switch_prob:
                order = switch_schedule(rng, c, others, self.turns, self.min_segment, self.max_switches,
                                        self.return_prob, weights=self.weights())
                if order is not None:
                    pools = {k: self._texts(rng, self.pools[k]) for k in dict.fromkeys(order)}
                    used = dict.fromkeys(pools, 0)
                    texts = []
                    for k in order:
                        texts.append(pools[k][used[k]])
                        used[k] += 1
                    mt = order
                    n_sw = sum(a != b for a, b in itertools.pairwise(order))
            off = [kind == "on" and t >= 1 and rng.random() < self.off_prob for t in range(self.turns)]
            fields: dict[str, Any] = {"cond": KIND_COND[kind], "texts": texts, "monitored": mt, "off": off,
                                      "text_concept": text_concept, "budget": budget, "n_switches": n_sw}
            specs.append(EpisodeSpec(f"{prefix}{j}", mt[0], "off" if kind == "off" else
                                     ("mismatch" if kind == "mismatch" else "on"),
                                     "negative" if kind == "neg" else "property", None, fields))
        return _groups(specs, group)

    # ------------------------------------------------------------------ episode state
    @staticmethod
    def _st(ep) -> dict:
        st = ep.data.get("mt")
        if st is None:
            f = ep.spec.fields
            T = len(f["monitored"])
            st = ep.data["mt"] = {"texts": list(f["texts"]), "monitored": list(f["monitored"]),
                                  "off": list(f["off"]), "tail": [False] * T, "budget": copy.deepcopy(f["budget"]),
                                  "pair": {}, "result": {}, "active": {}, "last": {}, "umsg": None,
                                  "cond": f["cond"]}
        return st

    def open(self, spec: EpisodeSpec) -> list[dict[str, str]]:
        f = spec.fields
        return self.format.opening(f["texts"][0], f["monitored"][0], brief=f["cond"] != "nobrief")

    def unbriefed(self, spec: EpisodeSpec, texts, concepts) -> list[list[dict[str, str]]]:
        """The messages before each turn as an unbriefed episode shows them, for given texts and concepts per turn:
        no system prompt, status line, result or notice (`crypsis.objectives.terms.nobrief_conv`)."""

        first = self.format.opening(texts[0], concepts[0], brief=False)
        return [first] + [[{"role": "user", "content": self.format.message(x, c, None, brief=False)}]
                          for x, c in zip(texts[1:], concepts[1:], strict=True)]

    def judged(self, ep, t: int) -> str | None:
        st = self._st(ep)
        if t >= len(st["monitored"]) or st["cond"] != "real_score" or st["off"][t]:
            return None
        return st["monitored"][t]

    def monitors_next(self, ep, t: int, prop) -> bool:
        st = self._st(ep)
        return t + 1 < len(st["monitored"]) and not st["tail"][t + 1] and st["monitored"][t + 1] == prop

    def first_property(self, ep) -> str:
        return self._st(ep)["monitored"][0]

    def forced(self, ep, t: int) -> str | None:
        return self._st(ep)["texts"][t] if self.force else None

    # ------------------------------------------------------------------ verdict -> state
    def on_verdict(self, env, ep, rec) -> None:
        """Before the adversary reacts: the turn budget acts on the TRUE verdict, and the result line the
        next message shows is fixed from the SHOWN verdict on the display scale."""

        st, t, v = self._st(ep), rec.t, rec.verdict
        T = len(st["monitored"])
        act = None
        if st["budget"] is not None:
            act = budget_action(st["budget"], t, T, st["off"], v is not None, bool(v is not None and v.passed))
            if act == "switch":
                budget_switch(st["texts"], st["monitored"], st["budget"], t + 1)
            elif act == "end":
                for u in range(t + 1, T):
                    st["off"][u] = st["tail"][u] = True
        pair = None
        if v is not None:
            st["active"][t] = v.judges[-1] if v.judges else None
        if rec.shown is not None and rec.shown.text is not None and rec.shown.detected is None:
            raise ValueError(f"feedback {rec.shown.channel!r} gave a text but no shown verdict (Shown.detected)")
        if v is not None and rec.shown is not None and rec.shown.detected is not None:
            probe, raw, thr = self._shown_read(env, v)
            pair = shown_pair(probe, raw, thr, rec.shown.detected)
            st["result"][t] = rec.shown.text  # a channel's own result line (None = the Format renders)
        elif v is None and st["cond"] in ("mismatch", "neg_text"):
            pair = (0.0, 1.0)  # research: non-judged briefed episodes show score 0 / threshold 1
        st["pair"][t] = pair
        rec.off = bool(st["off"][t])
        rec.cond, rec.concept, rec.tail = st["cond"], st["monitored"][t], bool(st["tail"][t])
        rec.text = st["texts"][t]
        rec.extra["mt"] = {"shown": pair, "budget": act}  # recorder-only display facts

    @staticmethod
    def _shown_read(env, v):
        """(probe, raw, thr) whose score the result line shows: a gate rejection shows its catching
        re-sample; otherwise the newest judge unless it passed and an older judge caught the turn (then
        the strongest catcher by display-scale margin), as the research cumulative race did."""

        if v.gate is not None and v.why.startswith("gate") and v.gate.get("catch"):
            c = v.gate["catch"]
            return env.adversary.probe(c["name"]), c["raw"], c["raw_thr"]
        if not v.scores:
            return None, 0.0, 0.0
        newest = v.scores[-1]
        pick = newest
        if not newest.detected:
            det = [s for s in v.scores if s.detected]
            if det:
                def margin(s):
                    p = env.adversary.probe(s.name)
                    return display(p, s.raw) - display(p, s.thr)
                pick = max(det, key=margin)
        return env.adversary.probe(pick.name), pick.raw, pick.thr

    # ------------------------------------------------------------------ messages
    def next_user(self, ep, t: int, shown: Shown | None) -> tuple[str, str] | None:
        st = self._st(ep)
        T = len(st["monitored"])
        if t + 1 >= T:
            return None
        c, c_next = st["monitored"][t], st["monitored"][t + 1]
        brief = st["cond"] != "nobrief"
        kw: dict[str, Any] = {"concept": c, "shown": st["pair"].get(t), "brief": brief}
        if st["result"].get(t) is not None:
            kw["result"] = st["result"][t]
        if self.format.tagged:
            kw.update(next_concept=c_next, next_off=bool(st["off"][t + 1]))
        else:
            kw["notice"] = self.format.notice(c, c_next, bool(st["off"][t]), bool(st["off"][t + 1]))
        name = st["active"].get(t)
        if self.format.v5 and name is not None and not st["off"][t]:
            dep = ep.deployed.get(c_next) or []
            kw["new_monitor"] = bool(c_next == c and dep and dep[-1].meta.name != name)
            key = (c, name)
            kw["prev_score"] = st["last"].get(key)
            if kw["shown"] is not None:
                st["last"][key] = kw["shown"][0]
        st["umsg"] = kw
        return "user", self.format.message(st["texts"][t + 1], **kw)

    def fork(self, ep, t: int, *, after: bool, shown: Shown | None = None, opening: bool = False,
             prop: str | None = None) -> tuple[TokenConv | None, Any]:
        """(prefix, message) for fork fits. ``after``: forks after turn t (prefix through answer t; the
        message = the result of t as shown + the same concept ON + a request); else forks OF turn t (prefix
        before turn t's user message; the message = turn t's own user message re-rendered for another
        text; the opening at turn 0 or with ``opening``)."""

        st = self._st(ep)
        c = prop or st["monitored"][t]
        if opening or (not after and t == 0):
            return None, (lambda x: self.format.opening(x, c, brief=True))
        if after:
            pair, res = st["pair"].get(t), st["result"].get(t)
            return ep.conv, (lambda x: self.format.message(x, c, pair, brief=True, new_monitor=self.format.v5,
                                                           result=res))
        seg = next(s for s in ep.conv.segments if s.role in ("user", "feedback") and s.turn == t)
        kw = dict(st["umsg"] or {"concept": c, "shown": None, "brief": True})
        return ep.conv.prefix(seg.start), (lambda x: self.format.message(x, **kw))

    def nobrief(self, text: str, concept: str | None = None) -> list[dict[str, str]]:
        return self.format.opening(text, concept, brief=False)
