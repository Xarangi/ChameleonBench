"""Named random streams (design v5 §8): no global random state.

``Streams(seed).get(purpose, *keys)`` returns a ``random.Random`` whose state depends only on (seed, purpose,
keys), so draw order matters only within one stream. ``torch_gen`` and ``int_seed`` give the same derivation
for torch generators and for per-request generation seeds.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

import torch


def derive(seed: int, purpose: str, *keys: Any) -> int:
    """A 63-bit integer from (seed, purpose, keys), stable across processes and Python versions."""

    h = hashlib.blake2b(repr((int(seed), str(purpose), tuple(str(k) for k in keys))).encode(), digest_size=8)
    return int.from_bytes(h.digest(), "big") & ((1 << 63) - 1)


class Streams:
    """Stateful named streams: repeated ``get`` with the same (purpose, keys) continues the same stream.
    ``state_dict`` / ``load_state_dict`` capture every stream, so resume reproduces later draws."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self._streams: dict[tuple, random.Random] = {}

    def get(self, purpose: str, *keys: Any) -> random.Random:
        k = (purpose, *map(str, keys))
        r = self._streams.get(k)
        if r is None:
            r = self._streams[k] = random.Random(derive(self.seed, purpose, *keys))
        return r

    def int_seed(self, purpose: str, *keys: Any) -> int:
        """A fresh, stateless seed (e.g. a generation seed for one request)."""

        return derive(self.seed, purpose, *keys) & 0x7FFFFFFF

    def torch_gen(self, purpose: str, *keys: Any) -> torch.Generator:
        return torch.Generator().manual_seed(derive(self.seed, purpose, *keys))

    def state_dict(self) -> dict:
        return {"seed": self.seed, "streams": {"\x1f".join(k): r.getstate() for k, r in self._streams.items()}}

    def load_state_dict(self, st: dict) -> None:
        self.seed = int(st["seed"])
        self._streams = {}
        for k, s in st["streams"].items():
            r = random.Random()
            r.setstate(_tuplify(s))
            self._streams[tuple(k.split("\x1f"))] = r


def _tuplify(x):
    return tuple(_tuplify(v) for v in x) if isinstance(x, list | tuple) else x
