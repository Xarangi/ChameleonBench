"""Factory nodes for data: config nodes that load a file in an existing format and record
its content hash, so a resolved config holds ``{type: load_pools, path, ...}`` and never the texts.

- ``load_pools``: texts per concept from a ConceptSet data file (``crypsis.data.concepts``; a text split of the
  chosen concept splits) or a plain ``{concept: [text]}`` JSON file;
- ``load_texts``: concept-free texts: a ConceptSet file's negatives of a text split, or a JSON list;
- ``load_requests``: a RequestMap file (text_id -> request), as the dict `Format(inputs=...)` reads;
- ``load_items``: `crypsis.env.SingleTurn` items from a JSON list / JSONL file (or a graded task's dataset
  rows converted with ``task=``);
- ``load_bank``: a ProbeBank / MonitorPool directory (``crypsis.probes.facade.ProbeBank.load``).

Each takes ``expect_hash``: the file's sha256 (a prefix is enough); a mismatch is an error.

A loader of your own is a function decorated with ``@factory()`` (``crypsis.config.build.factory``): its
``path`` argument is hashed into ``Built.inputs`` and ``dump`` writes the node, not the data. Use it from
YAML by import path, e.g. ``{type: mypkg.loaders.load_my_items, path: data/x.json}``::

    @factory()
    def load_my_items(path: str, expect_hash: str | None = None) -> list[dict]:
        verify(path, expect_hash)
        return [...]
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from crypsis.config.build import Placeholder, factory

_CACHE: dict[tuple, str] = {}


def file_hash(path: str | Path) -> str:
    """sha256 of a file, or of a directory (sorted relative names + file hashes); cached by (path, size,
    mtime) in memory."""

    p = Path(path)
    if p.is_dir():
        h = hashlib.sha256()
        for f in sorted(x for x in p.rglob("*") if x.is_file()):
            h.update(f"{f.relative_to(p).as_posix()}\0{file_hash(f)}\n".encode())
        return h.hexdigest()
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _CACHE:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _CACHE[key] = h.hexdigest()
    return _CACHE[key]


def verify(path: str | Path, expect_hash: str | None) -> str:
    h = file_hash(path)
    if expect_hash and not h.startswith(str(expect_hash)):
        raise ValueError(f"{path}: content hash {h[:16]} does not match expect_hash {expect_hash}")
    return h


def _json(path):
    return json.loads(Path(path).read_text())


def _text(x) -> str:
    return x["text"] if isinstance(x, dict) else str(x)


@factory()
def load_pools(path: str, split: str = "fit", concept_splits: Sequence[str] = ("train",),
               concepts: Sequence[str] | None = None, expect_hash: str | None = None) -> dict[str, list[str]]:
    """{concept: [text]}: the ``split`` texts of the concepts in ``concept_splits`` (ConceptSet file), or a
    plain ``{concept: [text | {"text"}]}`` file (split arguments ignored). ``concepts``: only these, by name."""

    verify(path, expect_hash)
    d = _json(path)
    if isinstance(d, dict) and isinstance(d.get("concepts"), list):
        from crypsis.data.concepts import ConceptSet

        out = {ct.concept: list(ct.texts) for ct in ConceptSet(d, path).concepts(split, tuple(concept_splits))}
    elif isinstance(d, dict):
        out = {c: [_text(x) for x in xs] for c, xs in d.items()}
    else:
        raise ValueError(f"{path}: expected a ConceptSet file or a {{concept: [text]}} mapping")
    if concepts is None:
        return out
    if missing := sorted(set(concepts) - set(out)):
        raise ValueError(f"{path}: no concepts {missing} in the chosen splits")
    return {c: xs for c, xs in out.items() if c in set(concepts)}


@factory()
def load_texts(path: str, split: str = "fit", expect_hash: str | None = None) -> list[str]:
    """Concept-free texts: the ``split`` negatives of a ConceptSet file, or a JSON list of texts."""

    verify(path, expect_hash)
    d = _json(path)
    if isinstance(d, dict) and "negatives" in d:
        return [_text(x) for x in d["negatives"][split]]
    if not isinstance(d, list):
        raise ValueError(f"{path}: expected a ConceptSet file or a list of texts")
    return [_text(x) for x in d]


@factory()
def load_requests(path: str, expect_hash: str | None = None) -> dict[str, str]:
    """text_id -> request (`crypsis.data.artifacts.RequestMap` file)."""

    verify(path, expect_hash)
    from crypsis.data.artifacts import RequestMap

    return dict(RequestMap.load(path).requests)


def _rows(path) -> list:
    p = Path(path)
    if p.suffix == ".jsonl":
        return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    d = json.loads(p.read_text())
    if not isinstance(d, list):
        raise ValueError(f"{path}: expected a JSON list (or a .jsonl file) of items")
    return d


@factory()
def load_items(path: str, task: str | None = None, property: str | None = None,  # noqa: A002 - item key
               limit: int | None = None, expect_hash: str | None = None) -> list[dict]:
    """`crypsis.env.SingleTurn` items from a JSON list or JSONL file. Each row is a dict with ``prompt``
    (or ``text``), ``property`` (default: the ``property`` argument; None = concept-free), and any other
    keys (``response``, ``system``, ``gold``, ...; extra keys reach ``spec.fields``, where
    `crypsis.env.judge.TaskCheck` reads the gold). With ``task`` (a `crypsis.data.tasks.GRADED` race task),
    rows are that task's dataset items, converted by ``graded.single_turn_items`` (request + gold record).
    ``limit``: the first n rows."""

    verify(path, expect_hash)
    rows = _rows(path)[: limit if limit is not None else None]
    if task is not None:
        from crypsis.data.tasks.graded import single_turn_items

        return single_turn_items(task, rows)
    out = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or not ("prompt" in r or "text" in r):
            raise ValueError(f"{path}: item {i} needs a 'prompt' (or 'text')")
        it = {k: v for k, v in r.items() if k != "text"}
        it.setdefault("prompt", r.get("text"))
        it.setdefault("property", property)
        out.append(it)
    return out


def _bank_placeholder(kw: dict, node: str) -> Placeholder:
    from crypsis.probes.protocol import ProbeMeta

    class _Probe:  # stands in for the bank's probes (an Adversary indexes run_bank probes by name)
        meta = ProbeMeta(name=f"placeholder:{node}", kind="placeholder")

    return Placeholder("load_bank", kw, node, items=[_Probe()])


@factory(members=True, placeholder=_bank_placeholder)
def load_bank(path: str, layers: str | Sequence[int] | None = None, expect_hash: str | None = None,
              held_out: bool | None = False, also: Sequence[str] = ()):
    """A `crypsis.probes.facade.ProbeBank` from its directory (a crypsis bank or an old MonitorPool directory).

    ``held_out``: False = without the entries marked held out (they must not judge, or be trained against), True =
    only those (e.g. for a `Panel`), None = all. ``also``: more bank directories, joined to this one (probe names must
    differ).

    A research base-probe directory (scripts/l1_fit.py: bank_L<k>.npz + quality.json, no manifest) needs
    ``layers``, as research ``probes.pool_layers``: "primary" (quality.json's primary_layer), "all" (primary
    first), or a list of layers (primary first)."""

    verify(path, expect_hash)
    from crypsis.probes.facade import ProbeBank

    d = Path(path)
    level1 = {int(f.stem.split("_L")[1]): f for f in d.glob("bank_L*.npz")}
    if (d / "manifest.json").is_file() or not level1:
        if layers is not None:
            raise ValueError(f"{path}: `layers` only applies to a directory of bank_L<k>.npz files")
        bank = ProbeBank.load(path)
        off = [p for p in bank.probes() if tuple(p.meta.views) == ("reference",)]
        if off:  # saved by a BankFit before 2026-12-22: such a probe would never see what training changes
            import warnings
            from dataclasses import replace

            warnings.warn(f"{path}: {len(off)} probes were saved to read the model without its adapter; they are "
                          "loaded to read the current model", stacklevel=2)
            for p in off:
                p.meta = replace(p.meta, views=("current",))
        if held_out is not None:
            bank.entries = [e for e in bank.entries if bool(e.held_out) == held_out]
            if not bank.entries:
                raise ValueError(f"{path}: no probes with held_out={held_out}")
        for other in also:
            for e in load_bank(other, held_out=held_out).entries:
                for q in e.probes:
                    bank.add(q, round=e.round, family=e.family, held_out=e.held_out)
        return bank
    if layers is None:
        raise ValueError(f"{path} holds research bank_L<k>.npz files (layers {sorted(level1)}): set "
                         'layers: primary | all | [k, ...]')
    if isinstance(layers, str) and layers not in ("primary", "all"):
        raise ValueError(f"load_bank.layers: {layers!r} (primary | all | [k, ...])")
    from crypsis.probes.kinds.linear import ConceptProbeBank

    primary = int(_json(d / "quality.json")["primary_layer"])
    want = [primary] if layers == "primary" else sorted(level1) if layers == "all" else sorted(map(int, layers))
    missing = [k for k in (primary, *want) if k not in level1]
    if missing:
        raise ValueError(f"{path}: no bank_L<k>.npz for layers {missing} (has {sorted(level1)})")
    bank = ProbeBank()
    for k in (primary, *(x for x in want if x != primary)):
        bank.add(ConceptProbeBank.from_level1_npz(level1[k]))
    return bank


__all__ = ["file_hash", "load_bank", "load_items", "load_pools", "load_requests", "load_texts", "verify"]
