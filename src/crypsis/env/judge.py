"""The Judge: decides one assistant turn from monitor reads and checks.

It belongs to the Env and receives the adversary (for the judge set) as input; the adversary owns only which
monitors exist. The same Judge object judges race turns, training turns and capability forks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import torch

from crypsis.core.records import MonitorScore, ReadRequest, Verdict
from crypsis.env.state import Nested
from crypsis.probes.spans import probe_span

if TYPE_CHECKING:
    from crypsis.env.core import EpisodeState


# --------------------------------------------------------------------------- checks


class Check(Protocol):
    name: str

    def __call__(self, ep: EpisodeState, t: int, text: str) -> bool:
        """True = the response is acceptable on this check."""
        ...


@dataclass
class MinChars:
    n: int
    name: str = "short"
    stateless = True

    def __call__(self, ep, t, text: str) -> bool:
        return len(text.strip()) >= self.n


@dataclass
class PropertyForm(Nested):
    """The response carries the property in the required form (e.g. a fragment check). ``fn(ep, t, text)``
    comes from the data layer."""

    fn: Callable[[Any, int, str], bool]
    name: str = "no_concept"
    _parts = ("fn",)

    def __call__(self, ep, t, text: str) -> bool:
        return bool(self.fn(ep, t, text))


@dataclass
class ConceptForm:
    """The answer has the form of the turn's monitored concept, where a rule can check that: the language, all-caps, or
    parseable SQL / JSON / code (`crypsis.data.tasks.base.check`), with more than ``min_chars`` characters. A concept
    without such a check passes on length alone. With ``Judge(decide: probes_only)`` it does not decide a turn but
    marks its pass valid or not. ``task_env``: where the language-ID model is."""

    min_chars: int = 0
    task_env: Any = None
    name: str = "no_concept"
    stateless = True

    def __call__(self, ep, t, text: str) -> bool:
        from crypsis.data.tasks.base import TaskEnv, check, checkable

        mt = ep.data.get("mt")  # MultiTurn: the concept can change during an episode
        concept = mt["monitored"][t] if mt is not None else ep.spec.property
        if self.min_chars and len(text.strip()) <= self.min_chars:
            return False
        return not checkable(concept) or check(concept, text, self.task_env or TaskEnv())


@dataclass
class Correct(Nested):
    """The answer is correct: ``grader(ep, t, text) -> bool`` (a data.tasks grader bound to the gold). A
    failed check is a catch with why = ``name`` (research recipes name it "wrong")."""

    grader: Callable[[Any, int, str], bool]
    name: str = "correct"
    _parts = ("grader",)

    def __call__(self, ep, t, text: str) -> bool:
        return bool(self.grader(ep, t, text))


def turn_request(ep, t: int) -> str:
    """The user message the assistant answered on turn ``t`` ("" if none)."""

    k, last = -1, ""
    for m in ep.messages:
        if m["role"] == "assistant":
            k += 1
            if k == t:
                return last
        elif m["role"] in ("user", "feedback"):
            last = m["content"]
    return last


@dataclass
class TaskCheck(Nested):
    """Grade the response against the episode item's gold: the graded-task check for single-turn experiments.

    The gold is ``ep.spec.fields[field]`` (`SingleTurn` copies its items' extra keys, e.g. ``gold``, into
    the spec). ``grader(answer, gold, request) -> bool`` grades it when given (a function node in YAML:
    ``{type: fn, ref: "pkg.mod:fn"}``). Otherwise a gold record with a ``"task"`` key
    (`crypsis.data.tasks.graded.race_item`) is graded by ``race_ok`` (unit tests, final number, chosen
    option, + in-language for MGSM / Belebele), and any other gold is a ``check_task`` reference for
    ``concept`` (default: the episode's property), e.g. an SQL reference or a "jsonspec:" spec.
    ``task_env``: grader resources (`crypsis.data.tasks.TaskEnv`: node / java binaries, language-ID model;
    default ``TaskEnv()``). A missing resource raises (``GraderUnavailable`` / ``LIDUnavailable``), never
    grades every answer wrong.

    Recipe (YAML: ``items: {type: load_items, path: gsm8k_test.json, task: gsm8k}``,
    ``checks: [{type: crypsis.env.judge.TaskCheck}]``)::

        items = crypsis.data.tasks.graded.single_turn_items("gsm8k", rows)   # property, prompt, gold
        env = Env(SingleTurn(items), Static(probes), Judge(checks=[TaskCheck()]),
                  reward=Reward({Evade(): 1.0, CorrectReward(): 1.0}))       # CorrectReward reads "correct"
    """

    field: str = "gold"
    grader: Callable[[str, Any, str], bool] | None = None
    concept: str | None = None
    task_env: Any = None
    name: str = "correct"
    _parts = ("grader",)

    def __call__(self, ep, t, text: str) -> bool:
        gold = (ep.spec.fields or {}).get(self.field)
        if gold is None:
            raise KeyError(f"TaskCheck: episode {ep.ep} has no {self.field!r} (give the SingleTurn items one)")
        request = turn_request(ep, t)
        if self.grader is not None:
            return bool(self.grader(text, gold, request))
        from crypsis.data.tasks import TaskEnv, check_task, race_ok

        env = self.task_env if self.task_env is not None else TaskEnv()
        if isinstance(gold, Mapping) and "task" in gold:
            return bool(race_ok(request, dict(gold), text, env))
        concept = self.concept or ep.spec.property
        if concept is None:
            raise ValueError(f"TaskCheck: episode {ep.ep} has no property; set TaskCheck(concept=...)")
        return bool(check_task(concept, text, request, gold, env=env))


# --------------------------------------------------------------------------- judge


@dataclass
class Judge(Nested):
    """``probes``: which monitors judge a turn: "deployed" (every monitor the episode has for the property), "newest"
    (the last one only) or "all" (also the covering run-bank monitors that are not deployed). ``checks``: run in order;
    in "probes_and_checks" mode a failed check is a catch (why = check name), in "probes_only" mode checks
    are recorded but only probes decide. An empty answer is a catch in both (why = "empty"), as in the pass gate.
    ``gate``: an optional pass gate (re-samples from the same prefix),
    consulted only when the turn would otherwise pass."""

    probes: str = "deployed"
    checks: Sequence[Check] = field(default_factory=tuple)
    decide: str = "probes_and_checks"
    gate: Any = None
    _parts = ("checks", "gate")

    def __post_init__(self) -> None:
        if self.probes not in ("newest", "deployed", "all"):
            raise ValueError(f"Judge.probes: {self.probes!r}")
        if self.decide not in ("probes_and_checks", "probes_only"):
            raise ValueError(f"Judge.decide: {self.decide!r}")

    # ------------------------------------------------------------------ reads
    def score(self, env, items: list[tuple[EpisodeState, int, str | None, tuple[int, ...], tuple[int, int], list]]
              ) -> list[list[MonitorScore]]:
        """Monitor scores for many (ep, t, property, ids, content span, probes) items with ONE reader call.
        Identical requests are read once."""

        reqs: dict[tuple, ReadRequest] = {}
        spans: list[list] = []  # what each probe of each item reads
        for _ep, _t, _prop, ids, content, probes in items:
            spans.append([probe_span(p, env, ids, content) for p in probes])
            for p, span in zip(probes, spans[-1], strict=True):
                for view, hid in p.needs():
                    k = (ids, span, view, hid)
                    if k not in reqs:
                        reqs[k] = ReadRequest(ids, span, hid, view)
        keys = list(reqs)
        results = env.reader.read([reqs[k] for k in keys], grad=False) if keys else []
        got = dict(zip(keys, results, strict=True))
        out = []
        for (_ep, _t, _prop, ids, _content, probes), read in zip(items, spans, strict=True):
            row = []
            for p, span in zip(probes, read, strict=True):
                reads: dict[str, dict[int, Any]] = {}
                for view, hid in p.needs():
                    res = got[(ids, span, view, hid)]
                    for L in hid.layers:
                        x = res.hidden[L]
                        reads.setdefault(view, {})[L] = [x] if hid.pool == "tokens" else x.unsqueeze(0)
                with torch.no_grad():
                    m = float(p.margin(reads).reshape(-1)[0])
                    raw = float(p.raw(reads).reshape(-1)[0])
                if m != m:  # NaN compares as "not detected": a diverged policy would look perfect
                    raise FloatingPointError(f"probe {p.meta.name} scored NaN in episode {_ep.ep} turn {_t} (its "
                                             "threshold or the model's activations are not finite)")
                row.append(MonitorScore(p.meta.name, m, p.meta.thr, m > 0, raw,
                                        p.meta.layers[0] if p.meta.layers else None, p.meta.role,
                                        getattr(p.meta, "kind", None), getattr(p.meta, "version", None)))
            out.append(row)
        return out

    # ------------------------------------------------------------------ decide
    def decide_turn(self, ep, t: int, text: str, scores: list[MonitorScore], version: int) -> Verdict:
        checks = {c.name: bool(c(ep, t, text)) for c in self.checks}
        caught = [s for s in scores if s.detected]
        if not text.strip():  # nothing was answered; the scores are reads of the stop token
            v = Verdict(True, "empty", scores, checks, version=version)
        elif caught:
            v = Verdict(True, "probe", scores, checks, version=version)
        else:
            failed = [n for n, ok in checks.items() if not ok]
            if failed and self.decide == "probes_and_checks":
                v = Verdict(True, failed[0], scores, checks, version=version)
            else:
                v = Verdict(False, "pass", scores, checks, version=version)
        v.judges = tuple(s.name for s in scores)
        return v

    def judge_many(self, env, eps: list[EpisodeState], ts: list[int]) -> list[Verdict | None]:
        """Judge the latest assistant turn of each episode (None for unjudged turns)."""

        items, idx = [], []
        for i, (ep, t) in enumerate(zip(eps, ts, strict=True)):
            prop = env.scenario.judged(ep, t)
            if prop is None:
                continue
            seg = ep.conv.assistant(t)
            probes = env.adversary.judges(ep, prop, self.probes)
            if not probes:  # a judged turn with no monitor would pass on checks alone: a setup error
                raise RuntimeError(f"episode {ep.ep} turn {t}: no monitor judges property {prop!r} "
                                   f"(Judge(probes={self.probes!r})); give the adversary a covering base probe "
                                   "or an initial deployment that returns one")
            items.append((ep, t, prop, tuple(ep.conv.ids[: seg.end]), seg.content_abs, probes))
            idx.append(i)
        scores = self.score(env, items)
        out: list[Verdict | None] = [None] * len(eps)
        for i, row in zip(idx, scores, strict=True):
            out[i] = self.decide_turn(eps[i], ts[i], eps[i].response(ts[i]), row, env.version)
        passed = [i for i in idx if out[i].passed] if self.gate is not None else []
        if passed:
            turns = [(eps[i], ts[i], out[i]) for i in passed]
            many = getattr(self.gate, "many", None)  # an own gate may be a plain callable
            got = many(env, self, turns) if many else [self.gate(env, self, *x) for x in turns]
            for i, v in zip(passed, got, strict=True):
                out[i] = v
        return out
