"""Named random streams (design v5 §8): no global random state.

``Streams(seed).get(purpose, *keys)`` returns a ``random.Random`` whose state depends only on (seed, purpose,
keys), so draw order matters only within one stream. ``torch_gen`` and ``int_seed`` give the same derivation
for torch generators and for per-request generation seeds.
"""

from __future__ import annotations

import contextlib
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
        self._streams: dict[tuple, random.Random] = {}  # run-scoped: persist across batches
        self._batch: dict[tuple, random.Random] = {}  # batch-scoped: dropped by end_batch()

    def batch(self, purpose: str, *keys: Any) -> random.Random:
        """A stream that lives until the next ``end_batch()`` (episode / turn / batch-keyed draws). Dropping
        them keeps the saved state small; a stream re-created after a drop restarts from its derived seed."""

        k = (purpose, *map(str, keys))
        r = self._batch.get(k)
        if r is None:
            r = self._batch[k] = random.Random(derive(self.seed, purpose, *keys))
        return r

    def end_batch(self) -> None:
        self._batch = {}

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
        pack = lambda d: {"\x1f".join(k): r.getstate() for k, r in d.items()}  # noqa: E731
        return {"seed": self.seed, "streams": pack(self._streams), "batch": pack(self._batch)}

    def load_state_dict(self, st: dict) -> None:
        self.seed = int(st["seed"])

        def unpack(d):
            out = {}
            for k, s in d.items():
                r = random.Random()
                r.setstate(_tuplify(s))
                out[tuple(k.split("\x1f"))] = r
            return out

        self._streams = unpack(st["streams"])
        self._batch = unpack(st.get("batch", {}))


@contextlib.contextmanager
def seeded(seed: int, device=None):
    """Run a block on torch's RNG seeded with ``seed`` and restore the global RNG state afterwards (CPU, and
    the CUDA device of ``device`` when it is a CUDA device), so sampling never disturbs the trainer's RNG."""

    devs = []
    dev = torch.device(device) if device is not None else None
    if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
        devs = [dev.index if dev.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(int(seed))
        yield


def _tuplify(x):
    return tuple(_tuplify(v) for v in x) if isinstance(x, list | tuple) else x
