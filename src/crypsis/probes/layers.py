"""Depth-relative layers: a layer written as a fraction of the model's depth.

Wherever a config names a layer it may use a fraction in (0, 1] instead of an integer: ``layer: 0.5``,
``layers: [0.25, 0.5]``, ``depth_layers: {ens4: [0.25, 0.3]}``, or a kind string ``"linear@0.3"``. `resolve_tree`
replaces every fraction by the layer round(f * depth) (halves round up, at most depth - 1, the research depth rule)
and returns what it replaced, so a run records integers. Integers are never touched. Components only ever see
integers; an unresolved kind string raises.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

LAYER_KEYS = ("layer", "layers", "depth_layers")
_KIND = re.compile(r"(?P<head>[A-Za-z_][\w.:]*(?:@v\d+)?@)(?P<f>\d*\.\d+)(?P<tail>(?:@v\d+)?)")


def resolve_layer(x: float, depth: int) -> int:
    """0.5 -> the middle layer of a ``depth``-layer model; an int is returned unchanged."""

    if isinstance(x, bool) or not isinstance(x, int | float):
        raise TypeError(f"layer {x!r}")
    if isinstance(x, int):
        return x
    if not 0.0 < x <= 1.0:
        raise ValueError(f"layer {x}: a depth fraction must be in (0, 1] (write absolute layers as integers)")
    return min(depth - 1, math.floor(x * depth + 0.5))


def resolve_kind(kind: str, depth: int) -> str:
    """"linear@0.3" -> "linear@10" (32 layers); any other string is returned unchanged."""

    m = _KIND.fullmatch(kind)
    return kind if m is None else f"{m['head']}{resolve_layer(float(m['f']), depth)}{m['tail']}"


def has_fractions(node: Any) -> bool:
    return bool(resolve_tree(node, 1_000_000)[1])


def resolve_tree(node: Any, depth: int) -> tuple[Any, dict[str, list]]:
    """(a copy of a config tree with every fraction resolved, {"path.to.node": [fraction, layer]})."""

    found: dict[str, list] = {}

    def walk(x, path, in_layers):
        at = ".".join(map(str, path))
        if isinstance(x, Mapping):
            return {k: walk(v, (*path, k), in_layers or k in LAYER_KEYS) for k, v in x.items()}
        if isinstance(x, list | tuple):
            out = [walk(v, (*path, i), in_layers) for i, v in enumerate(x)]
            if in_layers and any(isinstance(v, float) for v in x) and len(set(map(str, out))) < len(out):
                raise ValueError(f"{at}: {list(x)} gives layers {out} on a {depth}-layer model (repeated layer)")
            return out
        if isinstance(x, str):
            y = resolve_kind(x, depth)
        elif in_layers and isinstance(x, float):
            y = resolve_layer(x, depth)
        else:
            return x
        if y != x:
            found[at] = [x, y]
        return y

    return walk(node, (), False), found


__all__ = ["LAYER_KEYS", "has_fractions", "resolve_kind", "resolve_layer", "resolve_tree"]
