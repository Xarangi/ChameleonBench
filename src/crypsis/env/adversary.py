"""The adversary: which monitors exist and how they change.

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
from crypsis.env.state import load_part, part_state

if TYPE_CHECKING:
    from crypsis.env.core import Env, EpisodeState
    from crypsis.probes.protocol import Probe


def move(p, device: str):
    """``p`` on ``device`` (the Probe protocol does not ask for ``to``: an object without it stays as it is)."""

    return p.to(device) if callable(getattr(p, "to", None)) else p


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
    stateless = True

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
    (e.g. `crypsis.env.fitdata.ForkRefit`: fit data, kind choice, gate).

    ``standing``: kind -> the standing detector serving this batch (`crypsis.env.detectors.StandingDetector`).

    Turns-to-beat records. A fitted monitor's record {ep, property, kind, trigger, turns, beaten} starts when it is
    deployed first for a property or by a refit after a pass, counts the judged turns, and closes at the first pass
    (beaten) or the episode's end (censored). A refit after a catch joins the open record: the property has not been
    beaten yet. A "segment" record does the same per (episode, property) from its first judged turn. At a batch end
    the records of all processes are merged into ``beats`` = {"monitors", "segments"}, which adaptive kind choices
    and the scenario's curriculum learn from."""

    initial: Initial = field(default_factory=BaseBank)
    refit: Sequence[Trigger] = ()
    run_bank: list = field(default_factory=list)
    keep: str = "episode"
    fit: Any = None
    standing: dict[str, Any] = field(default_factory=dict, repr=False)
    beats: dict[str, list[dict]] = field(default_factory=lambda: {"monitors": [], "segments": []}, repr=False)
    _open: dict[tuple, dict] = field(default_factory=dict, repr=False)  # (list name, ep, property) -> record
    _closed: dict[str, list[dict]] = field(default_factory=lambda: {"monitors": [], "segments": []}, repr=False)
    _deferred: list[Callable[[], None]] = field(default_factory=list, repr=False)
    _promoted: list = field(default_factory=list, repr=False)  # keep="run": this batch's refits, joining the bank at its end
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
        self._start_record(ep, prop)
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
            self._promoted.append(probe)
        return AdversaryEvent("refit", probe.meta.name, {"property": prop})

    # ---------------------------------------------------------- fit log (recorders drain it)
    def log(self, env: Env, event: AdversaryEvent, ep: str | None = None, t: int | None = None) -> None:
        """Record an event that must reach the run records even if no TurnRecord carries it (every probe fit
        attempt: initial, refit, gate failure, per-batch)."""

        self._log.append({"batch": int(getattr(env, "batch", 0)), "ep": ep, "t": t, "event": event})
        shared = event.detail.get("trigger") in ("batch", "standing")  # one fit, which every process logs
        if event.kind == "fit" and not (shared and int(getattr(env, "rank", 0))):
            d = event.detail
            c = self._counts
            for k in ("sec_read", "sec_fit"):
                c[k] = c.get(k, 0.0) + float(d.get(k) or 0.0)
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
        out["standing"] = float(sum(getattr(p.meta, "role", None) == "standing" for p in self.run_bank)
                                + len(self.standing))
        for f in self.fitters():
            if hasattr(f, "metrics"):
                out.update(f.metrics())
        return out

    def defer(self, fn: Callable[[], None]) -> None:
        """Queue a run-scoped update for the next batch boundary."""

        self._deferred.append(fn)

    # ---------------------------------------------------------- hooks
    def on_turn(self, env: Env, ep: EpisodeState, t: int, verdict: Verdict | None,
                shown: Shown | None) -> list[AdversaryEvent]:
        for trig in self.refit:  # triggers that also learn from unmonitored turns
            if hasattr(trig, "observe"):
                trig.observe(env, self, ep, t, verdict)
        if verdict is not None:
            self._count_turn(ep, env.scenario.judged(ep, t), verdict.passed)
        if verdict is None or (verdict.passed and shown is not None and shown.suppress_refit):
            return []
        ev: list[AdversaryEvent] = []
        for trig in self.refit:
            ev.extend(trig(env, self, ep, t, verdict, shown))
        if verdict.passed and any(e.kind == "refit" for e in ev):
            self._start_record(ep, env.scenario.judged(ep, t))
        return ev

    # ---------------------------------------------------------- turns-to-beat records
    def _start_record(self, ep: EpisodeState, prop: str | None) -> None:
        c = (ep.deployed[prop][-1].meta.context or {}) if ep.deployed.get(prop) else {}
        if "fit" in c:  # a run-bank monitor has no record
            self._open["monitors", ep.ep, prop] = {"ep": ep.ep, "property": prop, "kind": c.get("kind"),
                                                   "trigger": c.get("trigger"), "turns": 0, "beaten": False}

    def _count_turn(self, ep: EpisodeState, prop: str | None, passed: bool) -> None:
        seen = ep.data.setdefault("segments", set())
        if prop not in seen:
            seen.add(prop)
            self._open["segments", ep.ep, prop] = {"ep": ep.ep, "property": prop, "turns": 0, "beaten": False}
        for which in ("monitors", "segments"):
            r = self._open.get((which, ep.ep, prop))
            if r is not None:
                r["turns"] += 1
                if passed:
                    self._closed[which].append({**self._open.pop((which, ep.ep, prop)), "beaten": True})

    def _promote(self, env: Env) -> None:
        """This batch's refits, of every process, join the run bank (by name with several processes, so that all hold
        the same bank)."""

        mine, self._promoted = self._promoted, []
        if int(getattr(env, "world_size", 1)) > 1:
            own = {p.meta.name: p for p in mine}
            device = str(getattr(getattr(env.reader, "policy", None), "device", "cpu"))
            parts = env.gather([move(p, "cpu") for p in mine])
            mine = [own.get(p.meta.name) or move(p, device)
                    for p in sorted((p for part in parts for p in part), key=lambda p: p.meta.name)]
        for p in mine:
            self.run_bank.append(p)
            self._by_name.setdefault(p.meta.name, p)

    def _merge_beats(self, env: Env) -> None:
        mine = self._closed
        for (which, _, _), r in self._open.items():
            mine[which].append(r)
        self._open, self._closed = {}, {"monitors": [], "segments": []}
        parts = env.gather(mine)
        self.beats = {w: sorted((r for p in parts for r in p[w]), key=lambda r: (r["ep"], str(r["property"])))
                      for w in mine}

    def fitters(self) -> list:
        """Every distinct fit pipeline: the adversary's, then the initial deployments' and triggers' own."""

        out: list = []

        def visit(o):
            if o is None:
                return
            f = getattr(o, "fit", None)
            if f is not None and not callable(f) and all(f is not x for x in out):
                out.append(f)
            for name in ("first", "switched", "fallback"):
                visit(getattr(o, name, None))

        visit(self)
        visit(self.initial)
        for t in self.refit:
            visit(t)
        return out

    def on_batch_start(self, env: Env) -> None:
        """Forget the previous batch's episode-scoped monitors (their episodes are over and the losses that
        resolved them by name have run); run-bank monitors stay resolvable."""

        keep = {p.meta.name for p in (*self.run_bank, *self.standing.values())}
        self._by_name = {k: v for k, v in self._by_name.items() if k in keep}

    def on_batch_end(self, env: Env) -> None:
        for trig in self.refit:  # run-scoped triggers (PerBatch) act at the boundary, then deferred updates
            hook = getattr(trig, "on_batch_end", None)
            if hook is not None:
                hook(env, self)
        todo, self._deferred = self._deferred, []
        for fn in todo:
            fn()
        if self.keep == "run":
            self._promote(env)
        self._merge_beats(env)
        for f in self.fitters():
            if hasattr(f, "on_batch_end"):
                f.on_batch_end(env, self.beats["monitors"])

    def state_dict(self) -> dict[str, Any]:
        """The complete run-scoped state, probe objects included (pickled by ``torch.save``): the run bank
        (base, promoted and standing monitors), the fit counters not yet reported by ``metrics()``, and the
        states of the initial deployment, the triggers and the fit pipeline (caches, buffers, items).
        Episode-scoped monitors are not saved: episodes end within a batch, and checkpoints are taken between
        batches."""

        if self._deferred or self._promoted:
            raise RuntimeError("Adversary.state_dict with pending run-scoped updates (call on_batch_end first)")

        return {"run_bank": list(self.run_bank), "counts": dict(self._counts),
                "initial": part_state(self.initial, "adversary.initial"), "fit": part_state(self.fit, "adversary.fit"),
                "refit": [part_state(t, f"adversary.refit[{i}]") for i, t in enumerate(self.refit)],
                "standing": dict(self.standing),
                "own_fits": [part_state(f, "a part's own fit") for f in self.fitters() if f is not self.fit]}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        off = [p.meta.name for p in st["run_bank"] if tuple(getattr(p.meta, "views", ())) == ("reference",)]
        if off:  # a BankFit bank from before 2026-12-22: `load_bank` repairs the file, but not a run's saved copy
            raise ValueError(f"this checkpoint's probes read the model without its adapter ({off[:3]}...), so hiding from "
                             "them trained nothing. Start a new run from it instead: trainer.init with state: false")
        self.run_bank[:] = list(st["run_bank"])
        self.standing = dict(st.get("standing", {}))
        self._by_name = {p.meta.name: p for p in (*self.run_bank, *self.standing.values())}
        self._deferred, self._promoted, self._log = [], [], []
        self._open, self._closed = {}, {"monitors": [], "segments": []}
        self._counts = dict(st.get("counts", {}))

        load_part(self.initial, st.get("initial"))
        load_part(self.fit, st.get("fit"))
        for t, s in zip(self.refit, st.get("refit", []), strict=False):
            load_part(t, s)
        for f, s in zip([f for f in self.fitters() if f is not self.fit], st.get("own_fits", []), strict=False):
            load_part(f, s)


def Static(probes: Sequence[Probe], k: int | None = None) -> Adversary:  # noqa: N802 - recipe-facing
    """A fixed bank: deploy the covering base monitors, never refit."""

    return Adversary(initial=BaseBank(k), refit=(), run_bank=list(probes))
