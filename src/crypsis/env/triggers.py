"""Refit triggers: when the adversary fits a new monitor (design v6 §4.1).

``Adversary(refit=[...])`` runs every trigger after each judged turn, on the TRUE verdict. A refit fits on
forks of the episode prefix (rendering the SHOWN verdict) through the adversary's `ForkRefit` and deploys
the new monitor for this episode before turn t + 1 (episode scope: immediate). ``refit=[]`` is the static
defender.

- `OnPass(p)`: after a pass, with probability ``p`` (research episode_refit_prob; the training rule);
- `OnCatch()`: after a catch (research TICA_REFIT_ON_CATCH, capfix rx);
- `EveryK(k)`: every k-th judged turn of a property, whatever the verdict (exogenous schedule);
- `PerBatch(fit, window)`: run-scoped: at each batch end, fit once on the judged turns of the last
  ``window`` batches and deploy the result to the run bank as a standing monitor (from the next batch).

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

    def __call__(self, env, adv, ep, t, verdict, shown) -> list[AdversaryEvent]:
        prop = env.scenario.judged(ep, t)
        n = ep.data.setdefault("judged_n", {})
        n[prop] = n.get(prop, 0) + 1
        if n[prop] % self.k or not _monitors_next(env, ep, t, prop):
            return []
        return refit_now(env, adv, ep, t, prop, shown, trigger="every_k", fit=self.fit)


@dataclass
class PerBatch:
    """A run-scoped standing monitor. Each judged turn is remembered as (episode id, t, property, token ids,
    content span, verdict); at ``on_batch_end`` the items of the last ``window`` batches go to
    ``fit(env, adv, items) -> probe | None`` and an accepted probe joins ``adv.run_bank`` with role
    "standing" (so every later episode's "all" judge set and loss terms see it). Nothing changes during a
    batch, so the result does not depend on how concurrently episodes are stepped."""

    fit: Callable[..., Any]
    window: int = 3
    _items: deque = field(default_factory=deque, repr=False)
    _batch: list = field(default_factory=list, repr=False)
    _n: int = 0

    def __call__(self, env, adv, ep, t, verdict, shown) -> list[AdversaryEvent]:
        seg = ep.conv.assistant(t)
        self._batch.append({"ep": ep.ep, "t": t, "property": env.scenario.judged(ep, t),
                            "ids": tuple(ep.conv.ids[: seg.end]), "span": seg.content_abs, "verdict": verdict})
        return []

    def on_batch_end(self, env, adv) -> None:
        parts = env.gather(self._batch)  # every process's judged turns (one part without data parallelism)
        merged = sorted((x for part in parts for x in part), key=lambda x: (x["ep"], x["t"]))
        self._items.append(merged)
        self._batch = []
        while len(self._items) > self.window:
            self._items.popleft()
        items = [x for b in self._items for x in b]
        import time

        t0 = time.perf_counter()
        probe = self.fit(env, adv, items) if items else None
        detail = {"concept": None, "scope": "run", "trigger": "batch", "attempt": 0, "kept": probe is not None,
                  "why": None if probe is not None else ("no_items" if not items else "fit_rejected"),
                  "n_items": len(items), "sec_fit": round(time.perf_counter() - t0, 3)}
        if probe is None:
            adv.log(env, AdversaryEvent("fit", None, detail))
            return
        from dataclasses import replace

        probe.meta = replace(probe.meta, role="standing", name=f"{probe.meta.name}@b{self._n}")
        self._n += 1
        adv._by_name[probe.meta.name] = probe
        adv.run_bank.append(probe)
        m = probe.meta
        detail.update({"concept": m.concept, "kind": m.kind, "layers": list(m.layers or ()), "thr": m.thr,
                       "auroc": m.auroc, "meta": m.to_dict() if hasattr(m, "to_dict") else None})
        adv.log(env, AdversaryEvent("fit", m.name, detail))

    def state_dict(self) -> dict:
        return {"n": self._n, "items": [list(b) for b in self._items], "batch": list(self._batch)}

    def load_state_dict(self, st: dict) -> None:
        self._n = int(st["n"])
        self._items = deque(list(b) for b in st.get("items", []))
        self._batch = list(st.get("batch", []))
