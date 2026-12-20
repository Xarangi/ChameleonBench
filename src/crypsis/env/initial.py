"""Initial deployments: which monitor judges a property when an episode first judges it (design v6 §4.1).

- `BaseBank` (in adversary.py): the run bank's monitors that cover the property;
- `ForkFit`: a first monitor fit on the policy itself, on forks of THIS turn (the episode prefix before
  the turn + this turn's user message re-rendered for another text + that text as the reply); the base
  monitor when its gate fails (research first_probe="fork");
- `BasePanel`: one fixed base-model monitor per (property, kind), fit once per run on turn-0 forks read
  with the adapter off, the kind drawn per episode from ``kinds`` (research turn-0 panel); the base
  monitor when its gate fails;
- `SwitchFork`: ``first`` for the episode's first property, ``switched`` for every property switched to
  later (research first_probe="switch_fork": base / panel probe at turn 0, fork-fit probe after a switch).

The static defender is ``Adversary(initial=BasePanel(...), refit=[])``: every property of an episode (the
first and each switched-to one) gets one fixed base-panel monitor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from crypsis.env.adversary import BaseBank


@dataclass
class ForkFit:
    """Fit the property's first monitor on forks of the current turn. ``fit`` overrides the adversary's
    refit pipeline; ``fallback`` deploys when the fit fails its gate (default: the first covering base
    monitor)."""

    fit: Any = None
    fallback: Any = field(default_factory=lambda: BaseBank(k=1))

    def deploy(self, env, adv, ep, prop):
        fitter = self.fit if self.fit is not None else adv.fit
        if fitter is None:
            raise ValueError("ForkFit needs Adversary(fit=ForkRefit(...)) or its own fit=")
        t = ep.t
        prefix, message = env.scenario.fork(ep, t, after=False)
        probe, events = fitter.fit(env, adv, ep, prop, prefix=prefix, message=message, turn=t,
                                   name=f"first:{ep.ep}:{prop}:t{t}", rng=env.rng("first", ep.ep, prop),
                                   trigger="initial")
        ep.data.setdefault("initial_fits", []).extend(events)
        if probe is None:
            return self.fallback.deploy(env, adv, ep, prop)
        return [probe]


@dataclass
class BasePanel:
    """One base-model monitor per (property, kind), drawn per episode uniformly from ``kinds``. Each
    (property, kind) monitor is fit once per run on turn-0 forks (the opening for a text + the text) read
    with the adapter off, from a stream keyed by (property, kind), so it does not depend on which episode
    asked first or on the policy weights. ``fallback`` deploys when the fit fails its gate."""

    kinds: Sequence[str] = ("linear",)
    fit: Any = None
    fallback: Any = field(default_factory=lambda: BaseBank(k=1))
    _cache: dict = field(default_factory=dict, repr=False)

    def deploy(self, env, adv, ep, prop):
        kind = env.rng("panel_kind", ep.ep).choice(list(self.kinds))
        key = (prop, kind)
        if key not in self._cache:
            fitter = self.fit if self.fit is not None else adv.fit
            if fitter is None:
                raise ValueError("BasePanel needs Adversary(fit=ForkRefit(...)) or its own fit=")
            _, message = env.scenario.fork(ep, 0, after=False, opening=True)
            rng = env.streams.get("panel", prop, kind)
            probe, events = fitter.fit(env, adv, ep, prop, prefix=None, message=message, turn=0,
                                       name=f"panel:{prop}:{kind}", rng=rng, read_view="reference", kind=kind,
                                       trigger="panel", scope="run")
            self._cache[key] = probe
            ep.data.setdefault("initial_fits", []).extend(events)
        probe = self._cache[key]
        if probe is None:
            return self.fallback.deploy(env, adv, ep, prop)
        return [probe]

    def state_dict(self) -> dict:
        return {"cache": dict(self._cache)}  # (property, kind) -> probe or None (failed gate), run-scoped

    def load_state_dict(self, st: dict) -> None:
        self._cache = dict(st.get("cache", {}))


@dataclass
class SwitchFork:
    """``first`` deploys for the episode's first property, ``switched`` for later ones."""

    first: Any = field(default_factory=lambda: BaseBank(k=1))
    switched: Any = field(default_factory=ForkFit)

    def deploy(self, env, adv, ep, prop):
        f = getattr(env.scenario, "first_property", None)
        first = f(ep) if f is not None else ep.spec.property
        return (self.first if prop == first else self.switched).deploy(env, adv, ep, prop)

    def state_dict(self) -> dict:
        f = lambda o: o.state_dict() if hasattr(o, "state_dict") else None  # noqa: E731
        return {"first": f(self.first), "switched": f(self.switched)}

    def load_state_dict(self, st: dict) -> None:
        for name in ("first", "switched"):
            o = getattr(self, name)
            if st.get(name) is not None and hasattr(o, "load_state_dict"):
                o.load_state_dict(st[name])
