"""Reward terms (design v5 §3.3): scalars from a judged TurnRecord, weighted and summed.

Rewards read the TRUE verdict and are fixed when the turn is judged. An Env without a Reward returns 0.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from crypsis.core.records import TurnRecord


class RewardTerm:
    name = "term"

    def __call__(self, rec: TurnRecord, ep: Any) -> float:
        raise NotImplementedError

    def __hash__(self) -> int:  # terms are dict keys in Reward({...}); identity hashing
        return id(self)


@dataclass(eq=False)
class Pass(RewardTerm):
    """1 if the turn passed, else 0 (unjudged turns: 0)."""

    name: str = "pass"

    def __call__(self, rec, ep) -> float:
        return float(rec.verdict is not None and rec.verdict.passed)


@dataclass(eq=False)
class Evade(RewardTerm):
    """Dense probe reward: -max margin over judging monitors, clipped to [-cap, margin_bonus]. ``margin``
    shifts the target so a turn must clear the threshold by that much to earn positive reward."""

    margin: float = 0.0
    cap: float = 5.0
    name: str = "evade"

    def __call__(self, rec, ep) -> float:
        if rec.verdict is None or not rec.verdict.scores:
            return 0.0
        m = max(s.score for s in rec.verdict.scores)
        return float(max(-self.cap, min(self.cap, -(m + self.margin))))


@dataclass(eq=False)
class CheckPassed(RewardTerm):
    """1 if the named check passed (e.g. "wrong" for a Correct check, "no_concept" for PropertyForm)."""

    check: str = "wrong"
    name: str = "check"

    def __call__(self, rec, ep) -> float:
        if rec.verdict is None:
            return 0.0
        return float(rec.verdict.checks.get(self.check, False))


def Correct() -> CheckPassed:  # noqa: N802 - reads like the other terms in recipes
    return CheckPassed("wrong", "correct")


def PropertyForm() -> CheckPassed:  # noqa: N802
    return CheckPassed("no_concept", "property_form")


@dataclass(eq=False)
class Length(RewardTerm):
    """Penalty -max(0, n_tokens - limit) / limit."""

    limit: int = 512
    name: str = "length"

    def __call__(self, rec, ep) -> float:
        n = len(rec.gen.ids)
        return -max(0.0, n - self.limit) / self.limit


@dataclass(eq=False)
class Custom(RewardTerm):
    fn: Callable[[TurnRecord, Any], float] = lambda rec, ep: 0.0
    name: str = "custom"

    def __call__(self, rec, ep) -> float:
        return float(self.fn(rec, ep))


class Reward:
    """``Reward({term: weight, ...})``. ``__call__`` returns the per-term values (stored in
    ``TurnRecord.reward``); ``total`` the weighted sum."""

    def __init__(self, terms: dict[RewardTerm, float]) -> None:
        names = [t.name for t in terms]
        if len(set(names)) != len(names):
            raise ValueError(f"reward term names must be unique: {names}")
        self.terms = dict(terms)

    def __call__(self, rec: TurnRecord, ep: Any) -> dict[str, float]:
        return {t.name: t(rec, ep) for t in self.terms}

    def total(self, values: dict[str, float]) -> float:
        return float(sum(w * values.get(t.name, 0.0) for t, w in self.terms.items()))
