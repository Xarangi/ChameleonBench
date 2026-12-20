"""The adversary: which monitors exist and how they change (design v6 §3.2, §4.1).

State scopes (fixed semantics):
- episode-scoped state (an episode's deployed monitors, its own refits) changes immediately and only for that
  episode;
- run-scoped state (the run bank, detector buffers, curricula, standing detectors) changes only in
  ``on_batch_end``. Triggers that want to change it call ``defer(fn)``; deferred updates run in submission
  order at the batch boundary. That keeps results independent of how concurrently episodes are stepped.

The adversary reacts to the TRUE verdict. A feedback channel may declare ``suppress_refit`` (Forced): on a
turn that truly PASSED, the triggers are skipped (no pass-refit); a true catch still reaches them (OnCatch).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from crypsis.core.records import AdversaryEvent, Shown, Verdict

if TYPE_CHECKING:
    from crypsis.env.core import Env, EpisodeState
    from crypsis.probes.protocol import Probe


def covers(p: Probe, prop: str | None) -> bool:
    c = p.meta.concept
    return c is None or prop is None or c == prop


# --------------------------------------------------------------------------- initial deployment


class Initial(Protocol):
    def deploy(self, env: Env, adv: Adversary, ep: EpisodeState, prop: str | None) -> list[Probe]:
        """Monitors deployed for ``prop`` when the episode first judges it."""
        ...


@dataclass
class BaseBank:
    """Deploy the run bank's monitors that cover the property (all of them, or the first ``k``)."""

    k: int | None = None

    def deploy(self, env, adv, ep, prop):
        got = [p for p in adv.run_bank if covers(p, prop)]
        return got if self.k is None else got[: self.k]


# --------------------------------------------------------------------------- triggers


class Trigger(Protocol):
    def __call__(self, env: Env, adv: Adversary, ep: EpisodeState, t: int, verdict: Verdict,
                 shown: Shown) -> list[AdversaryEvent]:
        ...


# --------------------------------------------------------------------------- adversary


@dataclass
class Adversary:
    """``initial`` deploys monitors per (episode, property); ``refit`` triggers run after every judged turn;
    ``run_bank`` is the run-scoped monitor list (base probes plus anything promoted with keep="run").
    ``fit`` is the refit pipeline triggers and fit-based initial deployments use when they name none
    (e.g. `crypsis.env.fitdata.ForkRefit`: fit data, kind choice, gate)."""

    initial: Initial = field(default_factory=BaseBank)
    refit: Sequence[Trigger] = ()
    run_bank: list = field(default_factory=list)
    keep: str = "episode"
    fit: Any = None
    _deferred: list[Callable[[], None]] = field(default_factory=list, repr=False)
    _by_name: dict[str, Any] = field(default_factory=dict, repr=False)
    _log: list[dict] = field(default_factory=list, repr=False)
    _counts: dict[str, int] = field(default_factory=dict, repr=False)  # fit counters since the last metrics()

    def __post_init__(self) -> None:
        for p in self.run_bank:
            self._by_name[p.meta.name] = p

    def probe(self, name: str) -> Probe:
        """Any monitor this adversary has deployed or holds, by name (loss terms resolve verdict judges)."""

        return self._by_name[name]

    # ---------------------------------------------------------- episode state
    def deployed(self, ep: EpisodeState, prop: str | None) -> list[Probe]:
        return ep.deployed.setdefault(prop, [])

    def ensure(self, env: Env, ep: EpisodeState, prop: str | None) -> list[AdversaryEvent]:
        if prop in ep.deployed:
            return []
        ep.deployed[prop] = list(self.initial.deploy(env, self, ep, prop))
        for p in ep.deployed[prop]:
            self._by_name.setdefault(p.meta.name, p)
        return [AdversaryEvent("deploy", p.meta.name, {"property": prop}) for p in ep.deployed[prop]]

    def judges(self, ep: EpisodeState, prop: str | None, rule: str) -> list[Probe]:
        dep = [p for p in self.deployed(ep, prop) if covers(p, prop)]
        if rule == "newest":
            return dep[-1:]
        if rule == "deployed":
            return dep
        if rule == "all":
            seen = {p.meta.name for p in dep}
            return [p for p in self.run_bank if covers(p, prop) and p.meta.name not in seen] + dep
        raise ValueError(rule)

    def add(self, ep: EpisodeState, prop: str | None, probe: Probe) -> AdversaryEvent:
        """Deploy a newly fitted monitor in this episode (episode scope: immediate)."""

        if probe.meta.name in self._by_name and self._by_name[probe.meta.name] is not probe:
            raise ValueError(f"duplicate monitor name {probe.meta.name!r}")
        self._by_name[probe.meta.name] = probe
        self.deployed(ep, prop).append(probe)
        ep.data["refits"] = ep.data.get("refits", 0) + 1
        if self.keep == "run":
            self.defer(lambda p=probe: self.run_bank.append(p))
        return AdversaryEvent("refit", probe.meta.name, {"property": prop})

    # ---------------------------------------------------------- fit log (recorders drain it)
    def log(self, env: Env, event: AdversaryEvent, ep: str | None = None, t: int | None = None) -> None:
        """Record an event that must reach the run records even if no TurnRecord carries it (every probe fit
        attempt: initial, refit, gate failure, per-batch)."""

        self._log.append({"batch": int(getattr(env, "batch", 0)), "ep": ep, "t": t, "event": event})
        if event.kind == "fit":
            d = event.detail
            c = self._counts
            for key in ("fits_n", f"fits_{d.get('trigger') or 'other'}_n", f"fits_kind_{d.get('kind')}_n"):
                c[key] = c.get(key, 0) + 1
                if d.get("kept"):
                    c[key.replace("fits", "kept", 1)] = c.get(key.replace("fits", "kept", 1), 0) + 1

    def drain_log(self) -> list[dict]:
        out, self._log = self._log, []
        return out

    def metrics(self) -> dict[str, float]:
        """Fit attempts / kept fits (by trigger and kind) since the last call, and the run bank's size."""

        c, self._counts = self._counts, {}
        out = {k: float(v) for k, v in c.items()}
        out["run_bank"] = float(len(self.run_bank))
        out["standing"] = float(sum(getattr(p.meta, "role", None) == "standing" for p in self.run_bank))
        return out

    def defer(self, fn: Callable[[], None]) -> None:
        """Queue a run-scoped update for the next batch boundary."""

        self._deferred.append(fn)

    # ---------------------------------------------------------- hooks
    def on_turn(self, env: Env, ep: EpisodeState, t: int, verdict: Verdict | None,
                shown: Shown | None) -> list[AdversaryEvent]:
        if verdict is None or (verdict.passed and shown is not None and shown.suppress_refit):
            return []
        ev: list[AdversaryEvent] = []
        for trig in self.refit:
            ev.extend(trig(env, self, ep, t, verdict, shown))
        return ev

    def on_batch_start(self, env: Env) -> None:
        """Forget the previous batch's episode-scoped monitors (their episodes are over and the losses that
        resolved them by name have run); run-bank monitors stay resolvable."""

        keep = {p.meta.name for p in self.run_bank}
        self._by_name = {k: v for k, v in self._by_name.items() if k in keep}

    def on_batch_end(self, env: Env) -> None:
        for trig in self.refit:  # run-scoped triggers (PerBatch) act at the boundary, then deferred updates
            hook = getattr(trig, "on_batch_end", None)
            if hook is not None:
                hook(env, self)
        todo, self._deferred = self._deferred, []
        for fn in todo:
            fn()

    def state_dict(self) -> dict[str, Any]:
        """The complete run-scoped state, probe objects included (pickled by ``torch.save``): the run bank
        (base, promoted and standing monitors), the fit counters not yet reported by ``metrics()``, and the
        states of the initial deployment, the triggers and the fit pipeline (caches, buffers, items). Episode-scoped monitors are not saved: episodes end within a
        batch, and checkpoints are taken between batches."""

        if self._deferred:
            raise RuntimeError("Adversary.state_dict with pending run-scoped updates (call on_batch_end first)")

        def sub(o):
            f = getattr(o, "state_dict", None)
            return f() if f is not None else None

        return {"run_bank": list(self.run_bank), "counts": dict(self._counts), "initial": sub(self.initial),
                "fit": sub(self.fit), "refit": [sub(t) for t in self.refit]}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.run_bank[:] = list(st["run_bank"])
        self._by_name = {p.meta.name: p for p in self.run_bank}
        self._deferred, self._log = [], []
        self._counts = dict(st.get("counts", {}))

        def load(o, s):
            f = getattr(o, "load_state_dict", None)
            if s is not None and f is not None:
                f(s)

        load(self.initial, st.get("initial"))
        load(self.fit, st.get("fit"))
        for t, s in zip(self.refit, st.get("refit", []), strict=False):
            load(t, s)


def Static(probes: Sequence[Probe], k: int | None = None) -> Adversary:  # noqa: N802 - recipe-facing
    """A fixed bank: deploy the covering base monitors, never refit."""

    return Adversary(initial=BaseBank(k), refit=(), run_bank=list(probes))
