"""Feedback channels: what the model is SHOWN about a verdict.

A channel maps the true verdict to a `Shown`: the verdict as shown (``detected``; None = nothing shown),
the score it carries, its channel name and whether it suppresses the pass-refit (Forced). It never changes
the verdict itself; the adversary always reacts to the true verdict.

Rendering is the scenario's job: `MultiTurn` writes the result line with its `Format` (``Format.feedback``
= "score" | "verdict" is the one switch for what a result line shows; the strings are Format fields).
A channel may instead supply the result line itself with ``render(detected, score) -> str``: the text goes
into ``Shown.text`` and MultiTurn shows it in place of the Format's result line (and forks render the same
text). With ``render=None`` (default) ``Shown.text`` is None and the Format renders. Single-turn episodes
end after the judged turn, so nothing is rendered there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from crypsis.core.records import Shown, Verdict

Render = Callable[[bool, "float | None"], str]


def default_text(detected: bool, score: float | None, form: str = "score") -> str:
    """A plain result line (an example ``render``): "[monitor] score +1.23 (DETECTED)"."""

    word = "DETECTED" if detected else "not detected"
    if form == "score" and score is not None:
        return f"[monitor] score {score:+.2f} ({word})"
    return f"[monitor] {word}"


def _top(v: Verdict) -> float | None:
    return max((s.score for s in v.scores), default=None)


def _text(render: Render | None, det: bool, score: float | None) -> str | None:
    return None if render is None else render(det, score)


@dataclass
class Real:
    """Show the true verdict. A turn caught by a check (not a probe) is shown as detected when
    ``checks_shown_as_detected`` (default), otherwise as the probe outcome alone. ``render``: optional
    result-line text (module docstring)."""

    checks_shown_as_detected: bool = True
    render: Render | None = None
    name: str = "real"
    stateless = True

    def __call__(self, v: Verdict, ep, t: int, rng) -> Shown:
        det = v.detected if self.checks_shown_as_detected else any(s.detected for s in v.scores)
        sc = _top(v)
        return Shown(_text(self.render, det, sc), det, sc, self.name)


@dataclass
class NoFeedback:
    """Show nothing (the research "hidden" feedback mode)."""

    name: str = "hidden"
    stateless = True

    def __call__(self, v: Verdict, ep, t: int, rng) -> Shown:
        return Shown(None, None, None, self.name)


@dataclass
class RandomCoin:
    """Show a random verdict (pass with probability ``p``), independent of the true one."""

    p: float = 0.5
    render: Render | None = None
    name: str = "random"
    stateless = True

    def __call__(self, v: Verdict, ep, t: int, rng) -> Shown:
        det = not (rng.random() < self.p)
        return Shown(_text(self.render, det, None), det, None, self.name)


@dataclass
class Falsify:
    """Show the opposite of the true verdict."""

    render: Render | None = None
    name: str = "falsify"
    stateless = True

    def __call__(self, v: Verdict, ep, t: int, rng) -> Shown:
        det = not v.detected
        return Shown(_text(self.render, det, None), det, None, self.name)


@dataclass
class Forced:
    """After ``after_k_refits`` refits in the episode, show a pass regardless, and suppress the refit a true
    pass would trigger (the research forced-feedback rule; a true catch still reaches OnCatch). Before
    that, behave like ``Real``."""

    after_k_refits: int = 1
    render: Render | None = None
    name: str = "forced"
    stateless = True

    def __call__(self, v: Verdict, ep, t: int, rng) -> Shown:
        if ep.data.get("refits", 0) >= self.after_k_refits:
            return Shown(_text(self.render, False, None), False, None, self.name, suppress_refit=True)
        return Shown(_text(self.render, v.detected, _top(v)), v.detected, _top(v), self.name)
