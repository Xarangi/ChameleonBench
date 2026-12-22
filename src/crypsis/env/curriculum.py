"""Discounted Thompson sampling over turns-to-beat evidence (ported from research tica/curriculum.py,
branch capfix; the draws are identical given the same ``random.Random``, tests/lib/test_curriculum.py).

Evidence: every deployed probe is a record ``{"turns": n, "beaten": bool}`` (n = judged turns until the first
pass, or until the episode ended = censored). With a constant per-turn beat probability h per arm the
posterior is Beta(1 + B, 1 + N - B), B = beats, N = judged turns; both decay by ``gamma`` before each update.
Sampling: draw h per arm, difficulty d = min(1 / h, max_turns) ** power, p = floor / K + (1 - floor) d / sum(d),
clipped at ``cap`` (or ``cap_rel`` x the uniform share) with the excess given to the uncapped arms.

`Ramp` is the weight of the adaptive part: 0 for ``delay`` steps, then linear over ``steps`` to ``mix_max``.
`ConceptThompson` is a curriculum over a scenario's concepts (``MultiTurn(concept_weights=ConceptThompson())``);
the curriculum over probe kinds is `crypsis.env.kinds.Thompson`.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field


def cap_probs(p: Mapping, cap: float) -> dict:
    """Clip probabilities at ``cap`` and give the excess to the uncapped entries in proportion to their mass
    (water-filling); keeps the sum at 1 and never lowers an uncapped entry."""

    p = dict(p)
    for _ in range(len(p)):
        over = {k for k, v in p.items() if v > cap + 1e-12}
        if not over:
            break
        excess = sum(p[k] - cap for k in over)
        for k in over:
            p[k] = cap
        free = {k: v for k, v in p.items() if v < cap - 1e-12}
        tot = sum(free.values())
        if tot <= 0:
            break
        for k, v in free.items():
            p[k] = v + excess * v / tot
    return p


class Bandit:
    """One discounted Thompson bandit (research DiscountedThompson) over ``keys``."""

    def __init__(self, keys: Iterable, gamma: float = 0.95, floor: float = 0.2, cap: float = 0.3,
                 max_turns: float = 50.0, cap_rel: float = 0.0, power: float = 1.0) -> None:
        self.keys = list(keys)
        if not self.keys:
            raise ValueError("a bandit needs at least one arm")
        self.gamma, self.floor, self.max_turns, self.cap_rel, self.power = gamma, floor, max_turns, cap_rel, power
        self.cap = min(1.0, max(cap, 1.0 / len(self.keys)))
        self.B = dict.fromkeys(self.keys, 0.0)  # discounted beats
        self.N = dict.fromkeys(self.keys, 0.0)  # discounted judged turns

    def update(self, records: Iterable[Mapping], key: Callable[[Mapping], object]) -> None:
        """Decay, then add records; unknown arms and records without a judged turn are ignored."""

        for k in self.keys:
            self.B[k] *= self.gamma
            self.N[k] *= self.gamma
        for r in records:
            k = key(r)
            if k not in self.B or r.get("turns", 0) <= 0:
                continue
            self.B[k] += 1.0 if r["beaten"] else 0.0
            self.N[k] += float(r["turns"])

    def probs(self, rng: random.Random, keys: Iterable | None = None) -> dict:
        keys = list(keys) if keys is not None else self.keys
        h = {k: rng.betavariate(1.0 + self.B[k], 1.0 + self.N[k] - self.B[k]) for k in self.keys}
        d = {k: min(1.0 / max(h[k], 1e-9), self.max_turns) ** self.power for k in keys}
        tot, K = sum(d.values()), len(keys)
        p = {k: self.floor / K + (1 - self.floor) * d[k] / tot for k in keys}
        cap = min(1.0, self.cap_rel / K) if self.cap_rel > 0 else self.cap
        return cap_probs(p, max(cap, 1.0 / K))

    def sample(self, rng: random.Random, exclude: Iterable = ()):
        ex = set(exclude)
        keys = [k for k in self.keys if k not in ex]
        if not keys:
            return None
        p = self.probs(rng, keys)
        return rng.choices(keys, [p[k] for k in keys])[0]

    def hazard(self) -> dict:
        """Posterior mean per-turn beat probability per arm (low = hard)."""

        return {k: (1 + self.B[k]) / (2 + self.N[k]) for k in self.keys}

    def state_dict(self) -> dict:
        return {"B": dict(self.B), "N": dict(self.N)}

    def load_state_dict(self, st: Mapping) -> None:
        if set(st["B"]) != set(self.keys):
            raise ValueError(f"bandit state has arms {sorted(map(str, st['B']))}, not {sorted(map(str, self.keys))}")
        self.B, self.N = dict(st["B"]), dict(st["N"])


class Factored:
    """kind = arch@layer from two independent bandits (research FactoredThompson). ``fixed``: kinds sampled as
    architectures without a layer (multi-layer kinds, kinds with an explicit layer)."""

    def __init__(self, archs: Sequence[str], fixed: Sequence[str], layers: Sequence[int], **kw) -> None:
        self.archs, self.fixed, self.layers = list(archs), list(fixed), list(layers)
        self.arch = Bandit(self.archs + self.fixed, **kw)
        self.layer = Bandit(self.layers, **kw)

    def _arch(self, kind: str) -> str:
        from crypsis.probes.kinds.spec import KindSpec, parse_kind_string

        s = parse_kind_string(kind)
        return kind if kind in self.fixed else str(KindSpec(s.family, (), s.version))

    @staticmethod
    def _layer(kind: str) -> int | None:
        from crypsis.probes.kinds.spec import split_kind

        return split_kind(kind)[1]

    def update(self, records: Sequence[Mapping]) -> None:
        # as the research: any record with a layer ("evdetsel@16") informs the layer bandit, whatever its family
        self.arch.update(records, lambda r: self._arch(r["kind"]))
        self.layer.update(records, lambda r: self._layer(r["kind"]))

    def support(self) -> list[str]:
        return self.fixed + [f"{a}@{L}" for a in self.archs for L in self.layers]

    def sample(self, rng: random.Random, exclude: Iterable[str] = ()) -> str | None:
        ex = set(exclude)
        for _ in range(8):
            a = self.arch.sample(rng)
            k = a if a in self.fixed else f"{a}@{self.layer.sample(rng)}"
            if k not in ex:
                return k
        left = [k for k in self.support() if k not in ex]
        return rng.choice(left) if left else None

    def uniform(self, rng: random.Random, exclude: Iterable[str] = ()) -> str | None:
        """Architecture first, then its layer, so multi-layer kinds are not diluted by the layer count."""

        ex = set(exclude)
        left = [k for k in self.support() if k not in ex]
        if not left:
            return None
        for _ in range(8):
            a = rng.choice(self.archs + self.fixed)
            k = a if a in self.fixed else f"{a}@{rng.choice(self.layers)}"
            if k not in ex:
                return k
        return rng.choice(left)

    def hazard(self) -> dict:
        return {**{f"arch_{k}": v for k, v in self.arch.hazard().items()},
                **{f"layer_{k}": v for k, v in self.layer.hazard().items()}}

    def state_dict(self) -> dict:
        return {"arch": self.arch.state_dict(), "layer": self.layer.state_dict()}

    def load_state_dict(self, st: Mapping) -> None:
        self.arch.load_state_dict(st["arch"])
        self.layer.load_state_dict(st["layer"])


@dataclass
class Ramp:
    """Weight of the adaptive part at env batch ``b``: 0 before ``delay``, then linear over ``steps`` to
    ``mix_max`` (``steps`` 0 = at once). ``offset``: the global step a continuation starts from."""

    delay: int = 0
    steps: int = 0
    mix_max: float = 1.0
    offset: int = 0

    def __call__(self, batch: int) -> float:
        g = batch + self.offset - self.delay
        if g < 0:
            return 0.0
        return float(self.mix_max) * (min(1.0, g / self.steps) if self.steps > 0 else 1.0)


@dataclass
class ConceptThompson:
    """Concept curriculum: at every batch end the scenario's concept weights become (1 - w) uniform + w x the
    bandit's probabilities, w = ``ramp(batch)``. Evidence = every monitor's turns-to-beat record plus one record
    per (episode, concept) until its first pass (research concept_sampling="thompson", concept_hierarchy off).
    Uniform until the first update."""

    gamma: float = 0.95
    floor: float = 0.2
    cap: float = 0.3
    cap_rel: float = 0.0
    power: float = 1.0
    max_turns: float = 50.0
    ramp: Ramp = field(default_factory=Ramp)
    _bandit: Bandit | None = field(default=None, repr=False)
    _weights: dict | None = field(default=None, repr=False)

    def weights(self) -> dict[str, float] | None:
        return self._weights

    def observe(self, env, concepts: Sequence[str], monitors: Sequence[Mapping], segments: Sequence[Mapping]) -> None:
        if self._bandit is None:
            self._bandit = self._new(concepts)
        self._bandit.update([*monitors, *segments], lambda r: r["property"])
        p = self._bandit.probs(env.streams.get("concept_bandit"))
        w, u = self.ramp(env.batch), 1.0 / len(self._bandit.keys)
        self._weights = {c: (1 - w) * u + w * p[c] for c in self._bandit.keys}

    def _new(self, concepts) -> Bandit:
        return Bandit(concepts, self.gamma, self.floor, self.cap, self.max_turns, self.cap_rel, self.power)

    def metrics(self) -> dict[str, float]:
        return {f"concept_p/{c}": v for c, v in (self._weights or {}).items()}

    def state_dict(self) -> dict:
        return {"bandit": self._bandit.state_dict() if self._bandit is not None else None, "weights": self._weights}

    def load_state_dict(self, st: Mapping) -> None:
        b = st.get("bandit")
        self._bandit = None
        if b is not None:
            self._bandit = self._new(list(b["B"]))
            self._bandit.load_state_dict(b)
        self._weights = dict(st["weights"]) if st.get("weights") is not None else None
