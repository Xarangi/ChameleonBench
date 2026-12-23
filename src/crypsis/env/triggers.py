"""Refit triggers: when the adversary fits a new monitor.

``Adversary(refit=[...])`` runs every trigger after each judged turn, on the TRUE verdict. A refit fits on
forks of the episode prefix (rendering the SHOWN verdict) through the adversary's `ForkRefit` and deploys
the new monitor for this episode before turn t + 1 (episode scope: immediate). ``refit=[]`` is the static
defender.

- `OnPass(p)`: after a pass, with probability ``p`` (research episode_refit_prob; the training rule);
- `OnCatch()`: after a catch (research TICA_REFIT_ON_CATCH, capfix rx);
- `EveryK(k)`: every k-th judged turn of a property, whatever the verdict (exogenous schedule);
- `PerBatch(fit, window, every, keep_last)`: run-scoped: every ``every`` batch ends, fit on the turns of the last
  ``window`` batches (e.g. `crypsis.env.batchfit.BatchFit`) and deploy the results to the run bank as standing
  monitors (from the next batch). The one refit that also works for single-turn episodes;
- `crypsis.env.detectors.StandingDetector`: run-scoped hiding detectors, refit at every batch end.

OnPass / OnCatch refit only when the scenario keeps monitoring the same property on the next turn
(``scenario.monitors_next(ep, t, prop)``: not the last turn, no switch, no turn-budget tail); an
unmonitored (off) next turn does not block a refit, exactly as in the research race.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from crypsis.core.records import AdversaryEvent
from crypsis.env.adversary import move
from crypsis.env.state import load_part, part_state


def _monitors_next(env, ep, t: int, prop) -> bool:
    f = getattr(env.scenario, "monitors_next", None)
    if f is None:  # never silently skip every refit
        raise TypeError(f"{type(env.scenario).__name__} has no monitors_next(ep, t, prop): refit triggers need it "
                        "(see crypsis.env.scenario.ScenarioHooks)")
    return bool(f(ep, t, prop))


def refit_now(env, adv, ep, t: int, prop, shown, *, trigger: str, fit=None) -> list[AdversaryEvent]:
    """Fit on forks after turn t (prefix through answer t + the shown verdict + a follow-up per text) and
    deploy the probe for this episode. Returns the fit events plus a "refit" / "refit_failed" event."""

    fitter = fit if fit is not None else adv.fit
    if fitter is None:
        raise ValueError("a refit trigger needs Adversary(fit=ForkRefit(...)) or its own fit=")
    prefix, message = env.scenario.fork(ep, t, after=True, shown=shown)
    k = ep.data.setdefault("fits", 0)
    ep.data["fits"] = k + 1
    name = f"refit:{ep.ep}:{prop}:t{t + 1}:{k}"
    probe, events = fitter.fit(env, adv, ep, prop, prefix=prefix, message=message, turn=t + 1, name=name,
                               rng=env.rng("refit", ep.ep, prop, t), trigger=trigger)
    if probe is None:
        events.append(AdversaryEvent("refit_failed", None, {"property": prop, "t": t, "trigger": trigger}))
        return events
    ev = adv.add(ep, prop, probe)
    ev.detail.update({"t": t, "trigger": trigger, "kind": probe.meta.context.get("kind", probe.meta.kind)})
    events.append(ev)
    return events


@dataclass
class OnPass:
    """Refit after a pass with probability ``p``; ``fit`` overrides the adversary's refit pipeline."""

    p: float = 1.0
    fit: Any = None
    stateless = True  # its own fit's state is saved by the adversary

    def __call__(self, env, adv, ep, t, verdict, shown) -> list[AdversaryEvent]:
        prop = env.scenario.judged(ep, t)
        if not verdict.passed or not _monitors_next(env, ep, t, prop):
            return []
        if env.rng("refit_p", ep.ep).random() >= self.p:
            return [AdversaryEvent("refit_skipped", None, {"property": prop, "t": t, "trigger": "pass"})]
        return refit_now(env, adv, ep, t, prop, shown, trigger="pass", fit=self.fit)


@dataclass
class OnCatch:
    """Refit after a catch (any why: a probe, a failed check, a failed pass gate). The event records whether
    the catch was an invalid answer (no probe fired)."""

    fit: Any = None
    stateless = True

    def __call__(self, env, adv, ep, t, verdict, shown) -> list[AdversaryEvent]:
        prop = env.scenario.judged(ep, t)
        if verdict.passed or not _monitors_next(env, ep, t, prop):
            return []
        ev = refit_now(env, adv, ep, t, prop, shown, trigger="catch", fit=self.fit)
        for e in ev:
            if e.kind in ("refit", "refit_failed"):
                e.detail["invalid"] = verdict.why not in ("probe", "gate_probe")
        return ev


@dataclass
class EveryK:
    """Refit after every ``k``-th judged turn of a property in an episode, whatever the verdict."""

    k: int = 4
    fit: Any = None
    stateless = True  # its own fit's state is saved by the adversary

    def __call__(self, env, adv, ep, t, verdict, shown) -> list[AdversaryEvent]:
        prop = env.scenario.judged(ep, t)
        n = ep.data.setdefault("judged_n", {})
        n[prop] = n.get(prop, 0) + 1
        if n[prop] % self.k or not _monitors_next(env, ep, t, prop):
            return []
        return refit_now(env, adv, ep, t, prop, shown, trigger="every_k", fit=self.fit)


@dataclass
class PerBatch:
    """Run-scoped refits. Each judged turn is remembered as a dict: ep, t, property, token ids, content span, verdict,
    judged, cond, text_property. At every ``every``-th batch end the items of the last ``window`` batches go to
    ``fit(env, adv, items)``, which returns a probe, None, or a list of probes and GateFails (`crypsis.env.batchfit.BatchFit`,
    or any callable). Accepted probes join ``adv.run_bank`` with role "standing": later episodes deploy them
    (`BaseBank`) and loss terms see them. ``keep_last``: how many of its probes to keep per concept, older ones retire
    (0 = all). A fit with ``all_turns = True`` also gets the unjudged turns. Nothing changes during a batch, so
    results do not depend on how concurrently episodes are stepped."""

    fit: Callable[..., Any]
    window: int = 3
    every: int = 1
    keep_last: int = 0
    save_items = True  # False (record.text: none): checkpoints leave out the window, which holds whole conversations
    _items: deque = field(default_factory=deque, repr=False)
    _batch: list = field(default_factory=list, repr=False)
    _n: int = 0  # probes named so far
    _ends: int = 0  # batch ends seen
    _mine: list = field(default_factory=list, repr=False)  # (concept, name) of the probes it added, oldest first

    def __post_init__(self) -> None:
        if self.window < 1 or self.every < 1 or self.keep_last < 0:
            raise ValueError("PerBatch: window and every must be >= 1, keep_last >= 0")

    @property
    def _all(self) -> bool:
        return bool(getattr(self.fit, "all_turns", False))

    def observe(self, env, adv, ep, t, verdict) -> None:
        if self._all:
            self._add(env, ep, t, verdict)

    def __call__(self, env, adv, ep, t, verdict, shown) -> list[AdversaryEvent]:
        if not self._all:
            self._add(env, ep, t, verdict)
        return []

    def _add(self, env, ep, t, verdict) -> None:
        from crypsis.env.scenario import episode_cond, text_property

        seg = ep.conv.assistant(t)
        self._batch.append({"ep": ep.ep, "t": t, "property": env.scenario.judged(ep, t),
                            "ids": tuple(ep.conv.ids[: seg.end]), "span": seg.content_abs, "verdict": verdict,
                            "judged": verdict is not None, "cond": episode_cond(ep.spec),
                            "text_property": text_property(env.scenario, ep, t)})

    def on_batch_end(self, env, adv) -> None:
        parts = env.gather(self._batch)  # every process's turns (one part without data parallelism)
        self._items.append(sorted((x for part in parts for x in part), key=lambda x: (x["ep"], x["t"])))
        self._batch = []
        while len(self._items) > self.window:
            self._items.popleft()
        self._ends += 1
        if self._ends % self.every:
            return
        items = [x for b in self._items for x in b]
        import time

        t0 = time.perf_counter()
        out = self.fit(env, adv, items) if items else None
        if int(getattr(env, "world_size", 1)) > 1:
            # every process fits the same rows, equal up to rounding: the first one's results are used everywhere
            many = isinstance(out, list | tuple)
            out = env.gather([move(x, "cpu") if hasattr(x, "meta") else x for x in (out if many else [out])])[0]
            device = str(getattr(getattr(env.reader, "policy", None), "device", "cpu"))
            out = [move(x, device) if hasattr(x, "meta") else x for x in out]
        detail = {"concept": None, "scope": "run", "trigger": "batch", "attempt": 0, "n_items": len(items),
                  "sec_fit": round(time.perf_counter() - t0, 3)}
        results = list(out) if isinstance(out, list | tuple) else [out]
        if not results or results == [None]:
            why = "no_items" if not items else "fit_rejected"
            adv.log(env, AdversaryEvent("fit", None, {**detail, "kept": False, "why": why}))
            return
        for r in results:
            if hasattr(r, "meta"):
                self._deploy(env, adv, r, detail)
            else:
                adv.log(env, AdversaryEvent("fit", None, {**detail, "kind": r.kind, "why": "gate", **r.info,
                                                          "kept": False}))
        self._retire(env, adv)

    def _deploy(self, env, adv, probe, detail: dict) -> None:
        from dataclasses import replace

        probe.meta = replace(probe.meta, role="standing", name=f"{probe.meta.name}@b{self._n}")
        self._n += 1
        adv._by_name[probe.meta.name] = probe
        adv.run_bank.append(probe)
        m = probe.meta
        self._mine.append((m.concept, m.name))
        info = getattr(probe, "fit_info", None) or {}
        adv.log(env, AdversaryEvent("fit", m.name, {
            **detail, **{k: info[k] for k in ("n_pos", "n_neg", "tpr_ic") if k in info}, "kept": True, "why": None,
            "concept": m.concept, "kind": m.kind, "layers": list(m.layers or ()), "thr": m.thr, "auroc": m.auroc,
            "meta": m.to_dict() if hasattr(m, "to_dict") else None}))

    def _retire(self, env, adv) -> None:
        if not self.keep_last:
            return
        gone = set()
        for c in {c for c, _ in self._mine}:
            gone |= {n for k, n in [x for x in self._mine if x[0] == c][: -self.keep_last]}
        # the finished batch's losses still find a retired monitor by name; the next batch start forgets it
        adv.run_bank[:] = [p for p in adv.run_bank if p.meta.name not in gone]
        self._mine = [x for x in self._mine if x[1] not in gone]
        for n in sorted(gone):
            adv.log(env, AdversaryEvent("retire", n, {"scope": "run", "trigger": "batch"}))

    def state_dict(self) -> dict:
        return {"n": self._n, "ends": self._ends, "mine": list(self._mine), "items": [list(b) for b in self._items] if self.save_items else [],
                "batch": list(self._batch) if self.save_items else [], "fit": part_state(self.fit, "PerBatch.fit")}

    def load_state_dict(self, st: dict) -> None:
        self._n, self._ends = int(st["n"]), int(st.get("ends", 0))
        self._mine = [tuple(x) for x in st.get("mine", [])]
        self._items = deque(list(b) for b in st.get("items", []))
        self._batch = list(st.get("batch", []))
        load_part(self.fit, st.get("fit"))
