"""Reading a run directory: ``open_run(path) -> Run``.

Steps after the last checkpoint are re-run on resume, so for every step the readers keep only the rows of the
LAST session that wrote that step (per stream). Metrics rows of one (session, step) are merged in order.
Run-scoped probe fits written by several ranks are kept once.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from functools import cached_property
from pathlib import Path

import yaml

from ..core.io import read_json
from .writers import read_gz_jsonl, read_jsonl_iter

_FILE = re.compile(r"^(?P<stem>[a-z]+)(?:\.s(?P<s>\d+))?(?:\.r(?P<r>\d+))?\.jsonl(?:\.gz)?$")


class Run:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not (self.path / "manifest.json").is_file():
            raise FileNotFoundError(f"not a run directory: {self.path}")

    @property
    def run_id(self) -> str:
        return self.path.name

    @cached_property
    def config(self) -> dict:
        return yaml.safe_load((self.path / "config.resolved.yaml").read_text()) or {}

    @property
    def config_input(self) -> str:
        return (self.path / "config.input.yaml").read_text()

    @property
    def manifest(self) -> dict:
        return read_json(self.path / "manifest.json")

    @property
    def events(self) -> list[dict]:
        return list(read_jsonl_iter(self.path / "events.jsonl"))

    # ------------------------------------------------------------------ streams
    def files(self, stem: str, rank: int | None = None) -> list[Path]:
        out = []
        for p in self.path.iterdir():
            m = _FILE.match(p.name)
            if m and m["stem"] == stem and (rank is None or (m["r"] is not None and int(m["r"]) == rank)):
                out.append((int(m["s"] or -1), int(m["r"] or 0), p))
        return [p for *_, p in sorted(out)]

    def _rows(self, stem: str, rank: int | None = None) -> Iterator[dict]:
        for p in self.files(stem, rank):
            yield from (read_gz_jsonl(p) if p.name.endswith(".gz") else read_jsonl_iter(p))

    def _cuts(self) -> dict[int, int]:
        """session -> the optimizer step its training resumed from (from ``resume_from`` events)."""

        out = {}
        for e in self.events:
            if e.get("event") == "resume_from" and e.get("step") is not None:
                out[int(e.get("session") or 0)] = int(e["step"])
        return out

    def _abandoned(self, session: int, step, cuts: dict[int, int], first: int) -> bool:
        """A row of ``session`` at ``step`` belongs to a branch a later session discarded: that session resumed
        from an earlier checkpoint. ``first``: the first step past checkpoint k is k+1 for metrics (1-based
        optimizer steps), k for turns (0-based env batches; one batch per optimizer step)."""

        if step is None:
            return False
        return any(s2 > session and step >= c + first for s2, c in cuts.items())

    def _last_session(self, stem: str, rank: int | None) -> dict:
        last: dict = {}
        cuts = self._cuts()
        for r in self._rows(stem, rank):
            if self._abandoned(r.get("session") or 0, r.get("step"), cuts, 0):
                continue
            s, st = r.get("session") or 0, r.get("step")
            if s >= last.get(st, -1):
                last[st] = s
        return last

    def _dedup(self, stem: str, rank: int | None = None) -> Iterator[dict]:
        last = self._last_session(stem, rank)
        for r in self._rows(stem, rank):
            if (r.get("session") or 0) == last.get(r.get("step")):
                yield r

    @property
    def metrics(self) -> list[dict]:
        """One merged row per step, from the last session that logged it; sorted by step."""

        by: dict = {}
        cuts = self._cuts()
        for r in self._rows("metrics"):
            st, s = r.get("step"), r.get("session") or 0
            if self._abandoned(s, st, cuts, 1):
                continue
            cur = by.get(st)
            if cur is None or s > cur[0]:
                by[st] = (s, dict(r))
            elif s == cur[0]:
                cur[1].update(r)
        return [by[k][1] for k in sorted(by, key=lambda x: (x is None, x if x is not None else 0))]

    def turns(self, rank: int | None = None) -> Iterator[dict]:
        return self._dedup("turns", rank)

    def text(self, rank: int | None = None) -> Iterator[dict]:
        return self._dedup("text", rank)

    def sources(self, rank: int | None = None) -> Iterator[dict]:
        return self._dedup("sources", rank)

    def probe_weights(self) -> dict:
        """name -> probe object, for every kept probe the run recorded (record.probe_weights). In an eval the key
        is ``s<seed>|<name>`` (as ``eid`` in the turns), since every seed fits its own probes under the same names.
        A later session's copy of a name wins (a resumed run re-fits the steps after its checkpoint). Run-scoped
        probes (the base panel) are fit by every process, equal up to rounding: the first process's copy is used.
        Otherwise two different probes of one name within a session raise."""

        import pickle

        out: dict = {}
        origin: dict = {}
        for path in sorted(self.path.glob("probe_weights.s*.pkl"),
                           key=lambda p: [int(x[1:]) for x in p.name.split(".")[1:3]]):
            with open(path, "rb") as f:
                while True:
                    try:
                        rec = pickle.load(f)
                    except EOFError:
                        break
                    except Exception:  # noqa: BLE001 - a record cut by a crash ends the file
                        break
                    for name, p in rec["probes"].items():
                        key = name if rec.get("seed") is None else f"s{rec['seed']}|{name}"
                        s, ctx = rec.get("session"), getattr(getattr(p, "meta", None), "context", None) or {}
                        if key in out and origin.get(key, (None, None))[0] == s and origin[key][1] != path and "ep" not in ctx:
                            continue
                        if origin.get(key, (None, None))[0] == s and key in out and pickle.dumps(out[key]) != pickle.dumps(p):
                            raise ValueError(f"{path}: two different probes named {key!r} in session {s}")
                        out[key], origin[key] = p, (s, path)
        return out

    def probes(self, rank: int | None = None) -> Iterator[dict]:
        seen: set = set()
        for r in self._dedup("probes", rank):
            if r.get("scope") == "run" or r.get("ep") is None:
                key = (r.get("session"), r.get("seed"), r.get("step"), r.get("event"), r.get("monitor"), r.get("concept"),
                       r.get("kind"), r.get("trigger"), r.get("attempt"), r.get("data_hash"))
                if key in seen:
                    continue
                seen.add(key)
            yield r

    # ------------------------------------------------------------------ evals / checkpoints
    @property
    def evals(self) -> dict[str, Path]:
        d = self.path / "evals"
        return {p.name: p for p in sorted(d.iterdir()) if p.is_dir()} if d.is_dir() else {}

    def eval(self, name: str) -> EvalRun:
        """One eval's records (``evals/<race>[@tag][@step]``): ``.summary``, ``.turns()``, ``.text()``,
        ``.probes()``, ``.probe_weights()``; its events are in this run's events (kind ``eval``)."""

        evs = self.evals
        if name not in evs:
            raise KeyError(f"no eval {name!r} in {self.path}; evals: {sorted(evs)}")
        return EvalRun(evs[name])

    def checkpoints(self) -> dict[int, Path]:
        d = self.path / "checkpoints"
        out = {}
        if d.is_dir():
            for p in d.iterdir():
                m = re.fullmatch(r"checkpoint-(\d+)", p.name)
                if m and p.is_dir():
                    out[int(m[1])] = p
        return dict(sorted(out.items()))

    def checkpoint(self, step: int | None = None) -> Path | None:
        """TRL's ``checkpoints/checkpoint-<step>`` (the latest when step is None); None if absent."""

        cks = self.checkpoints()
        if step is None:
            return cks[max(cks)] if cks else None
        return cks.get(int(step))


def open_run(path: str | Path) -> Run:
    return Run(path)


class EvalRun(Run):
    """An eval sub-directory of a run: the same record files as a run (one session), plus ``summary.json``."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_dir():
            raise FileNotFoundError(f"not an eval directory: {self.path}")

    @property
    def manifest(self) -> dict:
        return {}

    @property
    def events(self) -> list[dict]:
        return []

    @property
    def summary(self) -> dict:
        p = self.path / "summary.json"
        return read_json(p) if p.is_file() else {}
