"""Run-scoped state of the parts of an Env: who has some, and how it is saved.

Every part (scenario, initial deployment, trigger, fit pipeline, kind choice, judge, check, gate, feedback, reward
term) either has ``state_dict`` / ``load_state_dict`` or says ``stateless = True`` in its own class body. A part that
does neither raises when the Env is checkpointed or evaluated: its state would silently restart empty on resume and
leak from one evaluation seed into the next. The declaration is not inherited, so a subclass that adds state cannot
hide behind its parent's. Plain functions, methods and partials count as stateless.
"""

from __future__ import annotations

import functools
import types
from typing import Any

_PLAIN = (types.FunctionType, types.MethodType, types.BuiltinFunctionType, functools.partial, type)


def part_state(part: Any, where: str) -> Any:
    """The part's saved state, None when it has none."""

    if part is None or isinstance(part, _PLAIN):
        return None
    f = getattr(part, "state_dict", None)
    if callable(f):
        return f()
    if vars(type(part)).get("stateless") or getattr(part, "__dict__", {}).get("stateless"):
        return None
    raise TypeError(f"{where}: {type(part).__name__} has no state_dict / load_state_dict. Implement them if it keeps "
                    "anything between batches, or put `stateless = True` in the class body")


def load_part(part: Any, state: Any) -> None:
    if state is not None:
        part.load_state_dict(state)


class Nested:
    """A part whose only state is that of the parts in its ``_parts`` attributes (a part, a list of parts or None)."""

    _parts: tuple[str, ...] = ()

    def state_dict(self) -> dict:
        out = {}
        for n in self._parts:
            v, where = getattr(self, n), f"{type(self).__name__}.{n}"
            out[n] = [part_state(x, where) for x in v] if isinstance(v, list | tuple) else part_state(v, where)
        return out

    def load_state_dict(self, st: dict) -> None:
        for n in self._parts:
            v, s = getattr(self, n), st.get(n)
            if isinstance(v, list | tuple):
                for x, y in zip(v, s or [], strict=False):
                    load_part(x, y)
            else:
                load_part(v, s)


__all__ = ["Nested", "load_part", "part_state"]
