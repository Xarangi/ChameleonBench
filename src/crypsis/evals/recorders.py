"""Recorders: observe a race, never change it.

A recorder is called as ``recorder(record, episode)`` after each turn; ``bind(env, seed)`` (optional) is
called by `evaluate` before each seed and ``close()`` after the evaluation. Recorders read through the
Env's Reader under no_grad, draw from no RNG stream and write only ``record.extra``, so a race with and
without them is identical (tested).

- `Jsonl(path)`: one JSON row per turn, the same rows as ``Results.rows()`` (same per-seed episode index,
  budget-tail turns skipped) minus the probe kind / layer columns (filled from the run's monitor table);
- `Panel(probes)`: never-shown probes (held-out layers / kinds) read on every judged and monitor-off turn;
- `Counterfactual(repair)`: the turn's judges on a repaired answer (and on the same answer re-read as the
  control), e.g. a syntax repair, to test whether a pass rests on a broken answer.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from crypsis.evals.results import turn_row


@dataclass(eq=False)
class Jsonl:
    path: str | Path
    seed: int = field(default=0, init=False)
    _f: Any = field(default=None, init=False, repr=False)
    _idx: dict = field(default_factory=dict, init=False, repr=False)  # (seed, ep) -> per-seed episode index
    _n: dict = field(default_factory=dict, init=False, repr=False)  # seed -> episodes seen

    def __post_init__(self) -> None:
        self.path = Path(self.path)

    def in_run(self, session: int, rank: int) -> None:
        """In training: one file per launch and process (``<name>.s<session>.r<rank><suffix>``), as a run's own files."""

        self.path = self.path.with_name(f"{self.path.stem}.s{session}.r{rank}{self.path.suffix}")

    def bind(self, env, seed: int) -> None:
        self.seed = int(seed)
        if self._f is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(self.path, "w")  # noqa: SIM115 - closed in close()

    def __call__(self, rec, ep) -> None:
        if self._f is None:
            self.bind(None, self.seed)
        key = (self.seed, ep.ep)
        if key not in self._idx:  # episodes in the order they first step = the rollout's spec order
            self._idx[key] = self._n.get(self.seed, 0)
            self._n[self.seed] = self._idx[key] + 1
        if rec.tail:
            return
        i = self._idx[key]
        self._f.write(json.dumps(turn_row(self.seed, i, ep, rec), default=str) + "\n")
        self._f.flush()

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


def _score(env, ep, t, prop, probes: Sequence, ids=None, span=None):
    seg = ep.conv.assistant(t)
    ids = tuple(ep.conv.ids[: seg.end]) if ids is None else ids
    span = seg.content_abs if span is None else span
    return env.judge.score(env, [(ep, t, prop, ids, span, list(probes))])[0]


@dataclass(eq=False)
class Panel:
    """``probes``: monitors that never judge (e.g. held-out layers). Each judged or monitor-off turn gets
    ``record.extra["panel"][name] = {"detected", "margin", "layer", "kind"}``; probes with a concept score
    only turns of that concept."""

    probes: Sequence
    env: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.probes = list(self.probes)

    def bind(self, env, seed: int) -> None:
        self.env = env

    def __call__(self, rec, ep) -> None:
        if self.env is None:
            raise RuntimeError("Panel is not bound to an Env (evaluate / the trainer call bind(env, seed))")
        if not (rec.judged or rec.off):
            return
        prop = rec.property if rec.property is not None else rec.concept
        use = [p for p in self.probes if p.meta.concept in (None, prop)]
        if not use:
            return
        out = {}
        for p, s in zip(use, _score(self.env, ep, rec.t, prop, use), strict=True):
            out[p.meta.name] = {"detected": bool(s.detected), "margin": s.score, "layer": s.layer,
                                "kind": p.meta.kind}
        rec.extra["panel"] = out


@dataclass(eq=False)
class Counterfactual:
    """``repair(answer, request) -> str | None``. For each judged turn whose repair differs from the
    answer: the turn's judges on the prefix + the repaired text and on the prefix + the same answer
    re-tokenised (control, same read path): ``record.extra["cf"]``."""

    repair: Callable[[str, str], str | None]
    env: Any = field(default=None, init=False, repr=False)

    def bind(self, env, seed: int) -> None:
        self.env = env

    def _read(self, ep, t, prop, probes, text):
        env = self.env
        seg = ep.conv.assistant(t)
        prefix = ep.conv.prefix(seg.start)
        ids = env.chat.tokenizer(text, add_special_tokens=False)["input_ids"]
        c = env.chat.add_response(prefix, ids, text, t)
        sc = _score(env, ep, t, prop, probes, tuple(c.ids), c.segments[-1].content_abs)
        return {"det_active": bool(sc[-1].detected), "det_any": any(s.detected for s in sc),
                "margin": sc[-1].score}

    def __call__(self, rec, ep) -> None:
        if self.env is None:
            raise RuntimeError("Counterfactual is not bound to an Env (evaluate / the trainer call bind(env, seed))")
        if not rec.judged or rec.verdict is None:
            return
        rep = self.repair(rec.response, rec.request or "")
        if not rep or rep == rec.response:
            return
        probes = [self.env.adversary.probe(n) for n in rec.verdict.judges]
        if not probes:
            return
        rec.extra["cf"] = {"main_det": rec.verdict.detected, "same": self._read(ep, rec.t, rec.property, probes,
                                                                                 rec.response),
                           "repaired": self._read(ep, rec.t, rec.property, probes, rep), "repaired_text": rep}


__all__ = ["Counterfactual", "Jsonl", "Panel"]
