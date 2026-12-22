"""Kind strings: ONE parser for "fam", "fam@L", "fam@vN" and "fam@vN@L" (tokens in any order).

A kind string names a probe family, optionally placed at an absolute layer ("linear@22", the FINAL v2
depth axis) and/or pinned to a behaviour version ("pcaressel@v2"; see evdet.KIND_VERSIONS). This
module is a leaf (no registry import) so zoo.py and the registry can both use it;
`crypsis.probes.kinds.parse_kind` adds the registry check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_LAYER = re.compile(r"-?\d+")
_FRACTION = re.compile(r"\d*\.\d+")
_VERSION = re.compile(r"v(\d+)")


@dataclass(frozen=True)
class KindSpec:
    """A parsed kind string: family, explicitly placed absolute layers (empty = the caller's
    default) and version (None = unspecified, i.e. the family's default 1)."""

    family: str
    layers: tuple[int, ...] = ()
    version: int | None = None

    @property
    def layer(self) -> int | None:
        return self.layers[0] if self.layers else None

    def __str__(self) -> str:
        v = f"@v{self.version}" if self.version is not None else ""
        return self.family + v + "".join(f"@{L}" for L in self.layers)


def parse_kind_string(kind: str) -> KindSpec:
    """"maxpool@24" -> KindSpec("maxpool", (24,)); "pcaressel@v2@16" -> KindSpec("pcaressel",
    (16,), 2); "linear" -> KindSpec("linear"). Raises ValueError on a malformed string (empty
    family, an unknown token, more than one layer or version). No registry check."""

    fam, *toks = kind.split("@")
    if not fam:
        raise ValueError(f"kind {kind!r}: empty family")
    layers: list[int] = []
    version = None
    for t in toks:
        if (m := _VERSION.fullmatch(t)) is not None:
            if version is not None:
                raise ValueError(f"kind {kind!r}: more than one version")
            version = int(m.group(1))
        elif _LAYER.fullmatch(t):
            if layers:
                raise ValueError(f"kind {kind!r}: more than one layer")
            layers.append(int(t))
        elif _FRACTION.fullmatch(t):
            raise ValueError(f"kind {kind!r}: depth fraction {t} is not resolved to a layer (configs resolve it when "
                             "they are built; in Python call crypsis.probes.layers.resolve_kind(kind, depth))")
        else:
            raise ValueError(f"kind {kind!r}: bad token {t!r} (want @<layer> or @v<version>)")
    return KindSpec(fam, tuple(layers), version)


def split_kind(kind: str) -> tuple[str, int | None]:
    """"linear@22" -> ("linear", 22); "pcaressel@v2@16" -> ("pcaressel", 16); a plain kind ->
    (kind, None) = the concept's primary layer. The version, if any, is dropped."""

    s = parse_kind_string(kind)
    return s.family, s.layer


def split_version(kind: str) -> tuple[str, int | None]:
    """"pcaressel@v2@16" -> ("pcaressel@16", 2); "linear@20" -> ("linear@20", None)."""

    s = parse_kind_string(kind)
    return str(KindSpec(s.family, s.layers)), s.version
