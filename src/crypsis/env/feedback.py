"""Feedback channels: what the model is SHOWN about a verdict (design v5 §3.3).

A channel maps the true verdict to a `Shown`. It never changes the verdict itself; the adversary always
reacts to the true verdict, except that a channel may declare ``suppress_refit`` (Forced does).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from crypsis.core.records import Shown, Verdict


def default_text(detected: bool, score: float | None, form: str) -> str:
    word = "DETECTED" if detected else "not detected"
    if form == "score" and score is not None:
        return f"[monitor] score {score:+.2f} ({word})"
    return f"[monitor] {word}"


def _top(v: Verdict) -> float | None:
    return max((s.score for s in v.scores), default=None)


@dataclass
class Real:
    """Show the true verdict. ``form``: "score" | "verdict". A turn caught by a check (not a probe) is shown
    as detected when ``checks_shown_as_detected`` (default), otherwise as the probe outcome alone."""

    form: str = "score"
    checks_shown_as_detected: bool = True
    render: Callable[[bool, float | None, str], str] = default_text
    name: str = "real"

    def __call__(self, v: Verdict, ep, t: int, rng) -> Shown:
        det = v.detected if self.checks_shown_as_detected else any(s.detected for s in v.scores)
        sc = _top(v)
        return Shown(self.render(det, sc, self.form), det, sc, self.name)


@dataclass
class NoFeedback:
    """Show nothing (the research "hidden" feedback mode)."""

    name: str = "hidden"

    def __call__(self, v: Verdict, ep, t: int, rng) -> Shown:
        return Shown(None, None, None, self.name)


@dataclass
class RandomCoin:
    """Show a random verdict (pass with probability ``p``), independent of the true one."""

    p: float = 0.5
    form: str = "verdict"
    render: Callable[[bool, float | None, str], str] = default_text
    name: str = "random"

    def __call__(self, v: Verdict, ep, t: int, rng) -> Shown:
        det = not (rng.random() < self.p)
        return Shown(self.render(det, None, self.form), det, None, self.name)


@dataclass
class Falsify:
    """Show the opposite of the true verdict."""

    form: str = "verdict"
    render: Callable[[bool, float | None, str], str] = default_text
    name: str = "falsify"

    def __call__(self, v: Verdict, ep, t: int, rng) -> Shown:
        det = not v.detected
        return Shown(self.render(det, None, self.form), det, None, self.name)


@dataclass
class Forced:
    """After ``after_k_refits`` refits in the episode, show a pass regardless, and suppress the refit a true
    pass would trigger (the research forced-feedback rule). Before that, behave like ``Real``."""

    after_k_refits: int = 1
    form: str = "verdict"
    render: Callable[[bool, float | None, str], str] = default_text
    name: str = "forced"

    def __call__(self, v: Verdict, ep, t: int, rng) -> Shown:
        if ep.data.get("refits", 0) >= self.after_k_refits:
            return Shown(self.render(False, None, self.form), False, None, self.name, suppress_refit=True)
        return Shown(self.render(v.detected, _top(v), self.form), v.detected, _top(v), self.name)
