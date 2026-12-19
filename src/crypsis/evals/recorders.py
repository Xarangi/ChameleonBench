"""Recorders: observe a race, never change it (design v5 §0 principle 6, §7).

A recorder is called as ``recorder(record, episode)`` after each turn; ``bind(env, seed)`` (optional) is
called by `evaluate` before each seed and ``close()`` after the evaluation. Recorders read through the
Env's Reader under no_grad, draw from no RNG stream and write only ``record.extra``, so a race with and
without them is identical (tested).

- `Jsonl(path)`: one JSON row per turn (the `Results` row fields available at that point);
- `Panel(probes)`: never-shown probes (held-out layers / kinds) read on every judged and monitor-off turn;
- `Counterfactual(repair)`: the turn's judges on a repaired answer (and on the same answer re-read as the
  control), e.g. a syntax repair, to test whether a pass rests on a broken answer.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from crypsis.evals.results import turn_row


class Jsonl:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.seed = 0
        self._f = None
        self._idx: dict[str, int] = {}

    def bind(self, env, seed: int) -> None:
        self.seed = int(seed)
        if self._f is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(self.path, "w")  # noqa: SIM115 - closed in close()

    def __call__(self, rec, ep) -> None:
        if self._f is None:
            self.bind(None, self.seed)
        i = self._idx.setdefault(f"{self.seed}|{ep.ep}", len(self._idx))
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


class Panel:
    """``probes``: monitors that never judge (e.g. held-out layers). Each judged or monitor-off turn gets
    ``record.extra["panel"][name] = {"detected", "margin", "layer", "kind"}``; probes with a concept score
    only turns of that concept."""

    def __init__(self, probes: Sequence) -> None:
        self.probes = list(probes)
        self.env = None

    def bind(self, env, seed: int) -> None:
        self.env = env

    def __call__(self, rec, ep) -> None:
        if not (rec.judged or rec.off) or self.env is None:
            return
        prop = rec.property if rec.property is not None else rec.extra.get("mt", {}).get("concept")
        use = [p for p in self.probes if p.meta.concept in (None, prop)]
        if not use:
            return
        out = {}
        for p, s in zip(use, _score(self.env, ep, rec.t, prop, use), strict=True):
            out[p.meta.name] = {"detected": bool(s.detected), "margin": s.score, "layer": s.layer,
                                "kind": p.meta.kind}
        rec.extra["panel"] = out


class Counterfactual:
    """``repair(answer, request) -> str | None``. For each judged turn whose repair differs from the
    answer: the turn's judges on the prefix + the repaired text and on the prefix + the same answer
    re-tokenised (control, same read path): ``record.extra["cf"]``."""

    def __init__(self, repair: Callable[[str, str], str | None]) -> None:
        self.repair = repair
        self.env = None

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
        if not rec.judged or rec.verdict is None or self.env is None:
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
