"""Content-addressed probe cache: a fitted probe (or None) + info stored under a hash of everything
the fit depends on.

`CacheKey(model_id, data_digest, kind, layers, code_version, extra)` is explicit; its digest is
sha256 of the sorted-key JSON of those fields. `ProbeCache(root)` stores one `<digest>.pt` per key
({"bank", "info", "key"}, written atomically) -- the snapshot's panel-cache file format.

"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch



@dataclass(frozen=True)
class CacheKey:
    """Everything a cached fit depends on. `extra`: any further JSON-able inputs (gate, labels)."""

    model_id: str
    data_digest: str
    kind: str
    layers: tuple[int, ...]
    code_version: str
    extra: dict = field(default_factory=dict, hash=False)

    def to_json(self) -> str:
        d = asdict(self)
        d["layers"] = list(self.layers)
        return json.dumps(d, sort_keys=True, default=str)

    def digest(self, n: int = 24) -> str:
        return legacy_digest(self.to_json(), n)


def legacy_digest(key_json: str, n: int) -> str:
    """sha256 hex prefix of a key's JSON text (the snapshot's rule; n = 24 panel, 16 answer)."""

    return hashlib.sha256(key_json.encode()).hexdigest()[:n]


@lru_cache(1)
def code_version() -> str:
    """A hash of the code behind a cached fit (crypsis/probes, this module aside; the row assignment; the reads), so a
    changed fit misses the cache."""

    root = Path(__file__).parent
    files = [*sorted(p for p in root.rglob("*.py") if p.name != "cache.py"),
             root.parent / "env" / "fitdata.py", root.parent / "models" / "reader.py"]
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()[:16]


def data_digest(*parts: Any) -> str:
    """A content digest of fit inputs. Each part is a tensor, a list / tuple of tensors, a
    {layer: tensor | [tensors]} map or None (e.g. data_digest(P, N, NP)); the hash covers each
    part's position, structure (None, map keys in order, sequence lengths), and every tensor's
    shape, dtype and bytes (CPU), so regrouping the same tensors changes the digest."""

    h = hashlib.sha256()

    def walk(x, tag: str) -> None:
        if x is None:
            h.update(f"<{tag}:none>".encode())
        elif torch.is_tensor(x):
            t = x.detach().cpu().contiguous()
            h.update(f"<{tag}:t{tuple(t.shape)}{t.dtype}>".encode())
            h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
        elif isinstance(x, Mapping):
            h.update(f"<{tag}:map{len(x)}>".encode())
            for k, v in x.items():
                walk(v, f"{tag}/{k!r}")
        elif isinstance(x, (list, tuple)):
            h.update(f"<{tag}:seq{len(x)}>".encode())
            for i, v in enumerate(x):
                walk(v, f"{tag}.{i}")
        else:
            raise TypeError(f"data_digest: cannot hash a {type(x).__name__}")

    for i, p in enumerate(parts):
        walk(p, str(i))
    return h.hexdigest()[:24]


class ProbeCache:
    """Probes on disk under `root`, addressed by CacheKey digest (or a legacy digest)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path(self, key: CacheKey | str) -> Path:
        return self.root / f"{key if isinstance(key, str) else key.digest()}.pt"

    def load(self, key: CacheKey | str) -> tuple[Any, dict] | None:
        """(probe or None, info) on a hit, None on a miss."""

        p = self.path(key)
        if not p.exists():
            return None
        st = torch.load(p, map_location="cpu", weights_only=False)
        return st["bank"], st["info"]

    def save(self, key: CacheKey | str, probe: Any, info: dict) -> Path:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        st = {"bank": probe.to("cpu") if probe is not None else None, "info": info}
        if isinstance(key, CacheKey):
            st["key"] = key.to_json()
        tmp = p.with_suffix(f".tmp{os.getpid()}")
        torch.save(st, tmp)
        os.replace(tmp, p)  # atomic: concurrent jobs never read a partial file
        return p

    # snapshot panel cache: <sha256(key_json)[:24]>.pt

    # snapshot answer-probe cache: <sha256(key_json)[:16]>/{L{L}.pt, quality.json, key.json}
