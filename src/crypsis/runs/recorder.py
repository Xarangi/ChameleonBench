"""``RunRecorder``: the Env recorder that writes turns, text, sources and probe-fit rows.

It draws no random numbers and never mutates a TurnRecord (it does not even write ``extra``). Text sampling
(``record.text: sample:N``) picks the N episodes of each batch whose sha1(episode id) is smallest, so the choice
is deterministic and independent of RNG state. Selection and writes happen at ``on_batch_end`` (per rank).
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from .writers import GzAppender, append_rows, split_text, text_row, turn_row


def parse_text_mode(v: Any) -> tuple[str, int | None]:
    s = "all" if v is None or v is True else ("none" if v is False else str(v).strip())
    if s in ("all", "none"):
        return s, None
    if s.startswith("sample:"):
        n = int(s.split(":", 1)[1])
        if n < 0:
            raise ValueError(f"record.text: {v!r}")
        return "sample", n
    raise ValueError(f"record.text must be all | sample:N | none, got {v!r}")


def _h(x: Any) -> str:
    return hashlib.sha1(str(x).encode()).hexdigest()


class RunRecorder:
    """``recorder(rec, ep)`` per turn; ``on_batch_end(env)`` per batch; ``record_source(row, text)`` for step-level
    samples; ``close()`` at the end. Call ``attach(env)`` before the first turn (step = ``env.batch``)."""

    def __init__(self, rundir, session: int, rank: int = 0, record_cfg: dict | None = None, *, env=None,
                 context: dict | None = None) -> None:
        cfg = dict(record_cfg or {})
        self.rd, self.session, self.rank = rundir, int(session), int(rank)
        self.mode, self.n = parse_text_mode(cfg.get("text", "all"))
        self.turns = GzAppender(rundir.file("turns", session, rank))
        self.text = GzAppender(rundir.file("text", session, rank))
        self.sources = GzAppender(rundir.file("sources", session, rank))
        self.probes_path = rundir.file("probes", None, rank, "jsonl")
        self.context = dict(context or {})  # merged into every turns row (e.g. {"race": name, "seed": 0})
        self.env = env
        self._text: list[tuple[str, str, dict]] = []  # (kind, selection key, row)
        self._probes: list[dict] = []
        self._src_i = 0
        # record.probe_weights: kept (default) | all (same: rejected fits leave no probe) | none. Kept probes are
        # appended per batch as pickled {name: probe} records to probe_weights.s<k>.r<rank>.pkl
        self.weights_mode = str(cfg.get("probe_weights", "kept"))
        self.weights_path = rundir.file("probe_weights", session, rank, "pkl")
        self._weights: dict[str, Any] = {}

    def bind(self, env, seed: int) -> None:
        """Called by `crypsis.evals.evaluate` before each seed: rows carry the seed (episode ids repeat across
        seeds, so ``eid`` = ``s<seed>|<ep>`` stays unique). What the previous seed left is written first."""

        self.on_batch_end()
        self.env = env
        self.context["seed"] = int(seed)

    def attach(self, env) -> RunRecorder:
        self.env = env
        return self

    def _ids(self) -> dict[str, Any]:
        e = self.env
        step = getattr(e, "batch", None)
        return {"session": self.session, "rank": self.rank, "step": step, "batch": step,
                "version": getattr(e, "version", None), **self.context}

    # ------------------------------------------------------------------ per turn
    def __call__(self, rec, ep) -> None:
        ids = self._ids()
        row, moved = turn_row(rec, ep, ids, getattr(getattr(self.env, "scenario", None), "log_fields", None))
        self.turns.add(row)
        if self.mode != "none":
            self._text.append(("turn", rec.ep, text_row(rec, ids, moved)))
        self._drain()

    def _seed(self) -> dict[str, int]:
        """The eval seed, for rows and weight records (probe names repeat across an eval's seeds)."""

        return {"seed": self.context["seed"]} if "seed" in self.context else {}

    def _drain(self) -> None:
        adv = getattr(self.env, "adversary", None)
        drain = getattr(adv, "drain_log", None)
        if drain is None:
            return
        for item in drain():
            ev = item.get("event")
            detail = dict(getattr(ev, "detail", None) or {})
            name = getattr(ev, "monitor", None)
            if self.weights_mode != "none" and getattr(ev, "kind", None) == "fit" and name and detail.get("kept"):
                look = getattr(adv, "probe", None)  # resolvable until the next batch starts, or forever (run bank)
                try:
                    if look is not None:
                        p = look(name)  # stored on the CPU: a run must be readable without a GPU
                        self._weights[name] = p.to("cpu") if hasattr(p, "to") else p
                except KeyError:
                    pass
            self._probes.append({"session": self.session, "rank": self.rank, **self._seed(), "step": item.get("batch"),
                                 "ep": item.get("ep"), "t": item.get("t"), "event": getattr(ev, "kind", None),
                                 "monitor": getattr(ev, "monitor", None), "time": round(time.time(), 3),
                                 **json.loads(json.dumps(detail, default=str))})

    # ------------------------------------------------------------------ step-level samples
    def record_source(self, row: dict, text: Any = None) -> None:
        """One step-level sample (capability fork, anchor). ``row`` must hold no text (any is moved to the text
        file); ``text`` (str or dict) follows ``record.text``. Its selection key is row["id"] if present."""

        ids = self._ids()
        clean, moved = split_text(dict(row))
        key = str(row.get("id", f"{row.get('source')}#{self._src_i}"))
        self._src_i += 1
        out = {"session": self.session, "rank": self.rank, "step": row.get("step", ids["step"]), **clean}
        self.sources.add(out)
        if self.mode != "none" and (text is not None or moved):
            self._text.append(("source", key, {"session": self.session, "rank": self.rank, "step": out["step"],
                                               "kind": "source", "source": row.get("source"), "id": key,
                                               "text": text, "moved": moved}))

    # ------------------------------------------------------------------ batch end
    def _select(self) -> list[dict]:
        if self.mode == "all":
            return [r for _, _, r in self._text]
        keep: set[tuple[str, str]] = set()
        for kind in ("turn", "source"):
            keys = sorted({k for kd, k, _ in self._text if kd == kind}, key=_h)[: self.n]
            keep.update((kind, k) for k in keys)
        return [r for kd, k, r in self._text if (kd, k) in keep]

    def on_batch_end(self, env=None) -> None:
        if env is not None:
            self.env = env
        self._drain()
        if self.mode != "none":
            for r in self._select():
                self.text.add(r)
        self._text = []
        self._src_i = 0
        self.turns.flush()
        self.text.flush()
        self.sources.flush()
        append_rows(self.probes_path, self._probes)
        self._probes = []
        if self._weights:
            import pickle

            with open(self.weights_path, "ab") as f:
                pickle.dump({"session": self.session, "rank": self.rank, **self._seed(),
                             "step": getattr(self.env, "batch", None), "probes": dict(self._weights)}, f)
            self._weights = {}

    def close(self) -> None:
        self.on_batch_end()
