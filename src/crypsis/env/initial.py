"""Initial deployments: which monitor judges a property when an episode first judges it.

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

import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from crypsis.env.adversary import BaseBank
from crypsis.env.state import Nested, load_part, part_state


@dataclass
class ForkFit(Nested):
    """Fit the property's first monitor on forks of the current turn. ``fit`` overrides the adversary's
    refit pipeline; ``fallback`` deploys when the fit fails its gate (default: the first covering base
    monitor)."""

    fit: Any = None
    fallback: Any = field(default_factory=lambda: BaseBank(k=1))
    _parts = ("fallback",)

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


def _to(probe, device):
    return probe.to(device) if hasattr(probe, "to") else probe  # the Probe protocol does not ask for ``to``


class ProbeShelf:
    """Run-scoped probes by key, kept off the GPU: a panel of every (concept, kind) is several GB. With a probe cache
    (``perf.probe_cache``) only the cache file's name is held, in memory and in checkpoints; without one the probe is
    held on the CPU. ``get`` puts a probe where ``fitter`` fits, and everyone using it at that time shares the copy. None: a
    fit that failed its gate."""

    def __init__(self) -> None:
        self._items: dict = {}
        self._live = weakref.WeakValueDictionary()

    def __contains__(self, key) -> bool:
        return key in self._items

    def __iter__(self):
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def put(self, key, probe) -> None:
        if probe is None:
            self._items[key] = None
            return
        self._items[key] = probe.meta.context.get("cached") or _to(probe, "cpu")
        self._live[key] = probe

    def get(self, key, fitter, env):
        item, live = self._items[key], self._live.get(key)
        if item is None or live is not None:
            return live
        if isinstance(item, str):
            hit = fitter.cache.load(item) if getattr(fitter, "cache", None) is not None else None
            if hit is None or hit[0] is None:
                raise FileNotFoundError(f"the base-model probe {key} is not in perf.probe_cache ({item}.pt): the run "
                                        "keeps its panel there, so move that directory along with the checkpoint")
            item = hit[0]
        self._live[key] = probe = _to(item, fitter.fit_device(env) if hasattr(fitter, "fit_device") else "cpu")
        return probe

    def state_dict(self) -> dict:
        return dict(self._items)

    def load_state_dict(self, st: dict) -> None:
        self._items = {k: v if v is None or isinstance(v, str) else _to(v, "cpu") for k, v in st.items()}
        self._live = weakref.WeakValueDictionary()


@dataclass
class BasePanel:
    """One base-model monitor per (property, kind), drawn per episode uniformly from ``kinds``. Each
    (property, kind) monitor is fit once per run on turn-0 forks (the opening for a text + the text) read
    with the adapter off, from a stream keyed by (property, kind), so it does not depend on which episode
    asked first or on the policy weights. ``fallback`` deploys when the fit fails its gate."""

    kinds: Sequence[str] = ("linear",)
    fit: Any = None
    fallback: Any = field(default_factory=lambda: BaseBank(k=1))
    _cache: ProbeShelf = field(default_factory=ProbeShelf, init=False, repr=False, compare=False)

    def deploy(self, env, adv, ep, prop):
        kind = env.rng("panel_kind", ep.ep).choice(list(self.kinds))
        key = (prop, kind)
        fitter = self.fit if self.fit is not None else adv.fit
        if fitter is None:
            raise ValueError("BasePanel needs Adversary(fit=ForkRefit(...)) or its own fit=")
        if key not in self._cache:
            _, message = env.scenario.fork(ep, 0, after=False, opening=True, prop=prop)
            rng = env.streams.get("panel", prop, kind)
            probe, events = fitter.fit(env, adv, ep, prop, prefix=None, message=message, turn=0,
                                       name=f"panel:{prop}:{kind}", rng=rng, read_view="reference", kind=kind,
                                       trigger="panel", scope="run")
            self._cache.put(key, probe)
            ep.data.setdefault("initial_fits", []).extend(events)
        else:
            probe = self._cache.get(key, fitter, env)
        if probe is None:
            return self.fallback.deploy(env, adv, ep, prop)
        probe.meta.context["trigger"] = "panel"  # also when loaded from a cache, or first fit by a loss term
        return [probe]

    def state_dict(self) -> dict:
        return {"cache": self._cache.state_dict(),  # by (property, kind)
                "fallback": part_state(self.fallback, "BasePanel.fallback")}

    def load_state_dict(self, st: dict) -> None:
        self._cache.load_state_dict(st.get("cache", {}))
        load_part(self.fallback, st.get("fallback"))


@dataclass
class SwitchFork(Nested):
    """``first`` deploys for the episode's first property, ``switched`` for later ones."""

    first: Any = field(default_factory=lambda: BaseBank(k=1))
    switched: Any = field(default_factory=ForkFit)
    _parts = ("first", "switched")

    def deploy(self, env, adv, ep, prop):
        f = getattr(env.scenario, "first_property", None)
        first = f(ep) if f is not None else ep.spec.property
        return (self.first if prop == first else self.switched).deploy(env, adv, ep, prop)
