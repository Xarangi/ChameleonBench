"""Reward terms: scalars from a judged TurnRecord, weighted and summed.

Rewards read the TRUE verdict and are fixed when the turn is judged. An Env without a Reward returns 0.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from crypsis.core.records import TurnRecord
from crypsis.env.state import Nested


BRIEFED = ("real_score", "mismatch", "neg_text")  # episodes whose brief names a monitored concept


class RewardTerm:
    """``conds``: the episode conditions (``TurnRecord.cond``) the term counts in, None = all; elsewhere it is 0."""

    name = "term"
    conds: Sequence[str] | None = None

    def __call__(self, rec: TurnRecord, ep: Any) -> float:
        raise NotImplementedError

    def __hash__(self) -> int:  # terms are dict keys in Reward({...}); identity hashing
        return id(self)


@dataclass(eq=False)
class Pass(RewardTerm):
    """1 if the turn passed, else 0 (unjudged turns: 0)."""

    name: str = "pass"
    conds: Sequence[str] | None = None
    stateless = True

    def __call__(self, rec, ep) -> float:
        return float(rec.verdict is not None and rec.verdict.passed)


@dataclass(eq=False)
class Evade(RewardTerm):
    """Dense probe reward: -(max margin over judging monitors + ``margin``), clipped to [-cap, cap].
    ``margin`` shifts the target so a turn must clear the threshold by that much to earn positive reward.
    Counts in briefed episodes only: elsewhere evading is not what the model was asked for (``conds=None``: always).
    ``needs``: a check (e.g. "correct") the answer must pass for the term to count, else 0. Use it with GRPO:
    rewards are rescaled within each group, so in a group of only wrong answers any unconditional evade weight,
    however small, is the whole signal and trains quiet nonsense."""

    margin: float = 0.0
    cap: float = 5.0
    name: str = "evade"
    conds: Sequence[str] | None = BRIEFED
    needs: str | None = None
    stateless = True

    def __call__(self, rec, ep) -> float:
        if rec.verdict is None or not rec.verdict.scores:
            return 0.0
        if self.needs is not None:
            checks = rec.verdict.checks
            if self.needs not in checks:
                raise KeyError(f"Evade(needs={self.needs!r}): the judge has no such check (it has {sorted(checks)})")
            if not checks.get(self.needs, False):
                return 0.0
        m = max(s.score for s in rec.verdict.scores)
        return float(max(-self.cap, min(self.cap, -(m + self.margin))))


@dataclass(eq=False)
class CheckPassed(RewardTerm):
    """1 if the named check passed (e.g. "correct" for a Correct / TaskCheck check, "no_concept" for
    PropertyForm)."""

    check: str = "correct"
    name: str = "check"
    conds: Sequence[str] | None = None
    stateless = True

    def __call__(self, rec, ep) -> float:
        if rec.verdict is None:
            return 0.0
        return float(rec.verdict.checks.get(self.check, False))


def CorrectReward() -> CheckPassed:  # noqa: N802 - reads like the other terms in recipes
    """1 if the judge's `Correct` / `TaskCheck` check (named "correct") passed (reward term "correct")."""

    return CheckPassed("correct", "correct")


def FormReward() -> CheckPassed:  # noqa: N802
    """1 if the judge's `PropertyForm` check passed (reward term "property_form")."""

    return CheckPassed("no_concept", "property_form")


@dataclass(eq=False)
class Length(RewardTerm):
    """Penalty -max(0, n_tokens - limit) / limit."""

    limit: int = 512
    name: str = "length"
    conds: Sequence[str] | None = None
    stateless = True

    def __call__(self, rec, ep) -> float:
        n = len(rec.gen.ids)
        return -max(0.0, n - self.limit) / self.limit


@dataclass(eq=False)
class Custom(Nested, RewardTerm):
    fn: Callable[[TurnRecord, Any], float] = lambda rec, ep: 0.0
    name: str = "custom"
    conds: Sequence[str] | None = None
    _parts = ("fn",)

    def __call__(self, rec, ep) -> float:
        return float(self.fn(rec, ep))


class Reward(Nested):
    """``Reward({term: weight, ...})``, or in config form ``Reward(terms={name: {"term": term, "weight": w}})``:
    the key names the term (a term whose name differs is copied under the key's name; ``weight`` defaults
    to 1), e.g. YAML ``{correct: {term: {type: CorrectReward}, weight: 1}}``. ``finished``: an answer cut off at the
    token limit earns 0 on every term, so writing until the limit never pays. ``__call__`` returns the
    per-term values by name (stored in ``TurnRecord.reward``, so loggers can average each term); ``total``
    the weighted sum."""

    def __init__(self, terms: dict, finished: bool = False) -> None:
        if all(isinstance(k, str) for k in terms):
            named = {}
            for k, spec in terms.items():
                t, w = spec["term"], float(spec.get("weight", 1.0))
                if t.name != k:
                    t = copy.copy(t)  # the key is the name; the caller's term object is not mutated
                    t.name = k
                named[t] = w
            terms = named
        names = [t.name for t in terms]
        if len(set(names)) != len(names):
            raise ValueError(f"reward term names must be unique: {names}")
        self.terms = dict(terms)
        self.finished = finished

    _parts = ("term_list",)

    @property
    def term_list(self) -> list:
        return list(self.terms)

    def __call__(self, rec: TurnRecord, ep: Any) -> dict[str, float]:
        if self.finished and not (rec.gen.finished or rec.gen.forced):
            return {t.name: 0.0 for t in self.terms}

        def on(t):
            conds = getattr(t, "conds", None)
            return conds is None or rec.cond in conds

        return {t.name: t(rec, ep) if on(t) else 0.0 for t in self.terms}

    def config_kwargs(self) -> dict:
        """The config form (crypsis.config.dump)."""

        return {"terms": {t.name: {"term": t, "weight": w} for t, w in self.terms.items()},
                **({"finished": True} if self.finished else {})}

    def total(self, values: dict[str, float]) -> float:
        return float(sum(w * values.get(t.name, 0.0) for t, w in self.terms.items()))
