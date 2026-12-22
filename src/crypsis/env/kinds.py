"""Kind choice: which probe kind a (re)fit uses (``ForkRefit(kinds=...)``).

A picker has ``pick(rng, exclude=(), env=None) -> kind | None`` (None = nothing left), ``support()`` (every kind it
can return) and ``retries`` (how many other kinds follow a failed gate). Optional: ``observe(env, records)``
(turns-to-beat records of the finished batch, already merged over processes), ``state_dict`` /
``load_state_dict``, ``metrics()``. Pickers compose:

- `Fixed`, `Uniform`: one kind / uniform over a list;
- `Thompson`: adaptive, by how long each architecture and layer survives (crypsis.env.curriculum);
- `Mix(p, a, b)`: with probability p a kind from ``a``, else from ``b``. Detectors in half of the refits, 30% of
  those the step's standing detector::

      Mix(0.5, Mix(0.3, Standing(det), Uniform(det)), Thompson(kinds, layers), retries=3)

- `Standing`: the kinds a `crypsis.env.detectors.StandingDetector` trigger currently keeps (nothing is fit).
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from crypsis.env.curriculum import Factored, Ramp
from crypsis.env.state import Nested

STANDING = "standing:"  # prefix of a kind that deploys a standing detector


@dataclass
class Fixed:
    """Always ``kind`` (no replacement kind when its gate fails)."""

    kind: str = "linear"
    retries: int = 0
    stateless = True

    def support(self) -> list[str]:
        return [self.kind]

    def pick(self, rng: random.Random, exclude: Sequence[str] = (), env=None) -> str | None:
        return None if self.kind in exclude else self.kind


@dataclass
class Uniform:
    """A kind drawn uniformly from ``kinds`` (excluding kinds already tried for this refit); a failed gate
    is followed by up to ``retries`` other kinds (research refit_switch_max)."""

    kinds: Sequence[str] = ("linear",)
    retries: int = 3
    stateless = True

    def support(self) -> list[str]:
        return list(self.kinds)

    def pick(self, rng: random.Random, exclude: Sequence[str] = (), env=None) -> str | None:
        left = [k for k in self.kinds if k not in exclude]
        return rng.choice(left) if left else None


@dataclass
class Thompson:
    """Kinds that take the policy longer to beat are fit more often (research episode_kind_sampling="thompson").

    ``kinds``: architectures without a layer are placed at a sampled layer of ``layers`` (architecture and layer
    are two independent bandits); multi-layer kinds and "kind@L" are arms of their own. ``refits_only``: the
    turn-0 base-panel monitors, which this picker does not draw, are no evidence (research
    kind_bandit_refits_only). ``ramp``: weight of the bandit against a uniform draw (architecture first)."""

    kinds: Sequence[str] = ("linear",)
    layers: Sequence[int] = ()
    retries: int = 3
    gamma: float = 0.95
    floor: float = 0.2
    cap: float = 0.3
    max_turns: float = 50.0
    refits_only: bool = True
    ramp: Ramp = field(default_factory=Ramp)
    _bandit: Factored | None = field(default=None, repr=False)

    def _split(self) -> tuple[list[str], list[str]]:
        from crypsis.probes.kinds import PROBE_KINDS
        from crypsis.probes.kinds.spec import split_kind

        def placed(k):
            fam, L = split_kind(k)
            return L is None and not PROBE_KINDS.get(fam).multi_layer

        archs = [k for k in self.kinds if placed(k)]
        if archs and not self.layers:
            raise ValueError(f"Thompson: {archs} need layers= (or an explicit kind@layer)")
        return archs, [k for k in self.kinds if k not in archs]

    @property
    def bandit(self) -> Factored:
        if self._bandit is None:
            archs, fixed = self._split()
            # without layered architectures the layer bandit is never sampled; it still needs an arm
            self._bandit = Factored(archs, fixed, list(self.layers) or [0], gamma=self.gamma, floor=self.floor,
                                    cap=self.cap, max_turns=self.max_turns)
        return self._bandit

    def support(self) -> list[str]:
        archs, fixed = self._split()
        return [f"{a}@{L}" for a in archs for L in self.layers] + fixed

    def pick(self, rng: random.Random, exclude: Sequence[str] = (), env=None) -> str | None:
        w = self.ramp(int(getattr(env, "batch", 0)))
        if w < 1.0 and rng.random() >= w:
            return self.bandit.uniform(rng, exclude)
        return self.bandit.sample(rng, exclude)

    def observe(self, env, records: Sequence[Mapping]) -> None:
        self.bandit.update([r for r in records if not (self.refits_only and r["trigger"] == "panel")])

    def metrics(self) -> dict[str, float]:
        return {f"kind_hazard/{k}": float(v) for k, v in self.bandit.hazard().items()}

    def state_dict(self) -> dict:
        return self.bandit.state_dict()

    def load_state_dict(self, st: Mapping) -> None:
        self._bandit = None
        self.bandit.load_state_dict(st)


@dataclass
class Standing:
    """One of the standing detectors kept this batch (``adversary.standing``), restricted to ``kinds`` when
    given; None when none is kept. An episode that already runs that standing detector gets a per-refit fit of
    the same kind instead (`ForkRefit`)."""

    kinds: Sequence[str] = ()
    retries: int = 0
    stateless = True

    def support(self) -> list[str]:
        return [STANDING + k for k in self.kinds]

    def pick(self, rng: random.Random, exclude: Sequence[str] = (), env=None) -> str | None:
        have = env.adversary.standing if env is not None else {}
        names = [STANDING + k for k in (self.kinds or sorted(have)) if k in have]
        left = [k for k in names if k not in exclude]
        return rng.choice(left) if left else None


@dataclass
class Mix(Nested):
    """With probability ``p`` a kind from ``a``, else (or when ``a`` has none left) one from ``b``. ``retries``
    of the outermost picker is the one used."""

    p: float
    a: Any
    b: Any
    retries: int = 3
    _parts = ("a", "b")

    def __post_init__(self) -> None:
        if not 0.0 <= self.p <= 1.0:
            raise ValueError(f"Mix.p: {self.p!r}")

    def support(self) -> list[str]:
        return list(dict.fromkeys([*self.a.support(), *self.b.support()]))

    def pick(self, rng: random.Random, exclude: Sequence[str] = (), env=None) -> str | None:
        if rng.random() < self.p:
            k = self.a.pick(rng, exclude, env)
            if k is not None:
                return k
        return self.b.pick(rng, exclude, env)

    def _having(self, name: str):
        return [(n, getattr(x, name)) for n, x in (("a", self.a), ("b", self.b)) if hasattr(x, name)]

    def observe(self, env, records) -> None:
        for _, f in self._having("observe"):
            f(env, records)

    def metrics(self) -> dict[str, float]:
        return {k: v for _, f in self._having("metrics") for k, v in f().items()}


__all__ = ["STANDING", "Fixed", "Mix", "Standing", "Thompson", "Uniform"]
