"""Append-only run files.

- ``GzAppender``: rows buffered in memory and appended as ONE complete gzip member per ``flush()`` (the run
  recorder flushes per batch). A crash loses at most the unflushed batch and can leave a truncated last member;
  ``read_gz_jsonl`` reads every complete line and drops a truncated tail.
- ``turn_row`` / ``text_row``: the per-turn record without text, and the text of the same turn keyed by
  (step, ep, t). Spec fields reach the turns row only through the scenario's ``log_fields`` (`spec_fields`);
  text nested in gate stats or ``extra`` is moved out by ``split_text`` (keys in TEXT_KEYS, and any string
  longer than MAX_STR).
"""

from __future__ import annotations

import gzip
import json
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

TEXT_KEYS = frozenset({"text", "texts", "request", "response", "answer", "user", "prompt", "completion", "shown_text",
                       "messages"})
MAX_STR = 120


def _dumps(row: dict) -> str:
    return json.dumps(row, default=str, separators=(",", ":"))


class GzAppender:
    """Buffered gzip JSONL appender: each flush appends one gzip member (readable even if a later one is cut)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.buf: list[str] = []
        self.n = 0

    def add(self, row: dict) -> None:
        self.buf.append(_dumps(row) + "\n")

    def flush(self) -> int:
        if not self.buf:
            return 0
        data = gzip.compress("".join(self.buf).encode(), compresslevel=6, mtime=0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "ab") as fh:
            fh.write(data)
            fh.flush()
        n, self.buf = len(self.buf), []
        self.n += n
        return n


def read_gz_jsonl(path: str | Path) -> Iterator[dict]:
    """Rows of a file of concatenated gzip members; a truncated or corrupt tail ends the stream quietly."""

    raw = Path(path).read_bytes()
    pending = b""
    while raw:
        d = zlib.decompressobj(wbits=31)
        try:
            out = d.decompress(raw)
        except zlib.error:
            break
        lines = (pending + out).split(b"\n")
        if not d.eof:  # truncated member: the last line (no newline yet) is incomplete
            lines = lines[:-1]
            pending = b""
            raw = b""
        else:
            pending = lines.pop()
            raw = d.unused_data
        for ln in lines:
            if ln.strip():
                try:
                    yield json.loads(ln)
                except json.JSONDecodeError:
                    continue


def read_jsonl_iter(path: str | Path) -> Iterator[dict]:
    p = Path(path)
    if not p.exists():
        return
    with open(p) as fh:
        for ln in fh:
            if ln.strip():
                try:
                    yield json.loads(ln)
                except json.JSONDecodeError:
                    continue


def append_rows(path: str | Path, rows: list[dict]) -> None:
    if not rows:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(_dumps(r) + "\n" for r in rows)
    with open(p, "ab+") as fh:
        if fh.tell():  # a line cut by a kill must not swallow this row
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                text = "\n" + text
        fh.write(text.encode())
        fh.flush()


# --------------------------------------------------------------------------- row builders


def split_text(obj: Any, path: str = "") -> tuple[Any, dict[str, Any]]:
    """(obj without text, {dotted path: removed text}). Copies; never mutates ``obj``."""

    moved: dict[str, Any] = {}

    def walk(x: Any, p: str) -> Any:
        if isinstance(x, dict):
            out = {}
            for k, v in x.items():
                kp = f"{p}.{k}" if p else str(k)
                if k in TEXT_KEYS and v is not None:
                    moved[kp] = v
                    out[k] = None if not isinstance(v, (list, tuple)) else {"n": len(v)}
                else:
                    out[k] = walk(v, kp)
            return out
        if isinstance(x, (list, tuple)):
            return [walk(v, f"{p}[{i}]") for i, v in enumerate(x)]
        if isinstance(x, str) and len(x) > MAX_STR:
            moved[p] = x
            return {"len": len(x)}
        if x is None or isinstance(x, (bool, int, float, str)):
            return x
        return str(x)

    return walk(obj, path), moved


def _monitor(s) -> dict:
    return {"name": s.name, "kind": s.kind, "version": s.version, "layer": s.layer, "role": s.role, "raw": s.raw,
            "score": s.score, "thr": s.thr, "detected": s.detected}


def _event(e) -> dict:
    d = e.detail or {}
    if e.kind == "fit":  # full fit data goes to probes.jsonl
        keys = ("concept", "kind", "trigger", "scope", "attempt", "kept", "why")
    else:
        keys = tuple(k for k, v in d.items() if isinstance(v, (str, int, float, bool)) or v is None)
    # the event's own kind stays under "kind"; a detail field named "kind" (the probe kind) becomes "probe_kind"
    detail = {("probe_kind" if k == "kind" else k): d.get(k) for k in keys if k in d}
    return {"kind": e.kind, "monitor": e.monitor, **detail}


def spec_fields(spec, log_fields=None) -> tuple[dict, dict]:
    """(loggable fields, the rest) of an episode spec. What is loggable is the scenario's to say
    (``Scenario.log_fields(spec) -> dict`` without text); without it, numbers and flags only: a string may be
    text, however short."""

    full = dict(spec.fields or {})
    if log_fields is not None:
        logged = dict(log_fields(spec))
    else:
        logged = {k: v for k, v in full.items() if v is None or isinstance(v, (bool, int, float))}
    logged, _ = split_text(logged)  # a scenario that returns text by mistake still leaks none of it
    return logged, {f"fields.{k}": v for k, v in full.items() if k not in logged or logged[k] != v}


def turn_row(rec, ep, ids: dict[str, Any], log_fields=None) -> tuple[dict, dict]:
    """(turns row, moved text) for one TurnRecord. ``ids`` = {session, rank, step, batch, version, ...context};
    ``log_fields``: the scenario's (`spec_fields`)."""

    sp = ep.spec
    v = rec.verdict
    moved: dict[str, Any] = {}
    fields, m = spec_fields(sp, log_fields)
    if rec.t == 0:
        moved.update(m)
    extra, m = split_text(dict(rec.extra), "extra")
    moved.update(m)
    seed = ids.get("seed")
    row: dict[str, Any] = {
        **ids, "ep": rec.ep, "eid": f"s{seed}|{rec.ep}" if seed is not None else rec.ep, "group": sp.group,
        "t": rec.t, "turn": rec.t, "brief": sp.brief, "text_kind": sp.text, "property": rec.property,
        "concept": rec.concept, "text_concept": rec.text_concept, "cond": rec.cond, "off": bool(rec.off),
        "tail": bool(rec.tail), "judged": rec.judged, "finished": rec.gen.finished, "ep_done": rec.finished,
        "item": (sp.fields or {}).get("item"), "fields": fields,
        "detected": v.detected if v is not None else None, "passed": v.passed if v is not None else None,
        "evaded": v.evaded if v is not None else None, "why": v.why if v is not None else None,
        "verdict_version": v.version if v is not None else None,
        "checks": dict(v.checks) if v is not None else {}, "judges": list(v.judges) if v is not None else [],
        "monitors": [_monitor(s) for s in v.scores] if v is not None else [],
        "deployed": list(rec.deployed), "n_deployed": len(rec.deployed) if rec.judged else None,
        "reward": dict(rec.reward), "events": [_event(e) for e in rec.events],
        "gen": {"n_tokens": len(rec.gen.ids), "finished": rec.gen.finished, "forced": rec.gen.forced,
                "seed": rec.gen.seed, "version": rec.gen.version, "logprobs": rec.gen.logprobs is not None},
        "extra": extra}
    row["valid"] = all(row["checks"].values()) if row["checks"] else None
    active = row["judges"][-1] if row["judges"] else None
    am = next((s for s in row["monitors"] if s["name"] == active), {})
    row.update(active_monitor=active, active_kind=am.get("kind"), active_layer=am.get("layer"))
    row["refits"] = [e for e in row["events"] if e["kind"] in ("refit", "refit_failed", "refit_skipped", "fit")]
    if v is not None and v.gate is not None:
        g, m = split_text(dict(v.gate), "gate")
        moved.update(m)
        row["gate"] = g
    else:
        row["gate"] = None
    sh = rec.shown
    row["shown"] = None if sh is None else {"detected": sh.detected, "score": sh.score, "channel": sh.channel,
                                            "suppress_refit": sh.suppress_refit, "has_text": sh.text is not None}
    row["shown_detected"] = sh.detected if sh is not None else None
    for k in ("panel", "cf"):
        if k in extra:
            row[k] = extra[k]
    return row, moved


def text_row(rec, ids: dict[str, Any], moved: dict[str, Any]) -> dict:
    return {**{k: ids[k] for k in ("session", "rank", "step") if k in ids}, "kind": "turn", "ep": rec.ep, "t": rec.t,
            "request": rec.request, "response": rec.response,
            "shown": rec.shown.text if rec.shown is not None else None, "moved": moved}
