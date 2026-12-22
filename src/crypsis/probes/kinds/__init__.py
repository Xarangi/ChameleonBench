"""Probe kinds: the PROBE_KINDS registry (kind family name -> KindInfo), kind-string parsing and
the state loaders MonitorPool uses.

Kind names are the snapshot's: "linear", "mlp", "ood", every probe_zoo kind (ZOO_KINDS, MCK_KINDS)
and the hiding detectors (evdet KINDS). A kind string is "fam", "fam@L" (L an absolute layer),
"fam@vN" (behaviour version) or "fam@vN@L" (kinds.spec).

Fits dispatch on `KindInfo.fit` alone. A kind outside the package is named by the import path of its
KindInfo (kinds/registry.py shows one).
"""

from __future__ import annotations

from collections.abc import Callable

from crypsis.probes.kinds import evdet, linear, mlp, ood, zoo
from crypsis.probes.kinds.registry import FitRequest, KindInfo, KindRegistry
from crypsis.probes.kinds.spec import KindSpec, parse_kind_string, split_kind, split_version


PROBE_KINDS = KindRegistry("probe kind")


def _register() -> None:
    from crypsis.probes import fit as F

    PROBE_KINDS.register("linear", KindInfo("linear", F.fit_linear_kind, layer_maps=True))
    PROBE_KINDS.register("mlp", KindInfo("mlp", F.fit_mlp_kind, layer_maps=True, needs_gate=True))
    PROBE_KINDS.register("ood", KindInfo("ood", F.fit_ood_kind, role="detector", generic=True, fpr=0.01))
    for k in dict.fromkeys((*zoo.ZOO_KINDS, *zoo.MCK_KINDS)):
        PROBE_KINDS.register(k, KindInfo(
            k, F.fit_zoo_kind, multi_layer=k in zoo.ENS_KINDS or k in zoo.TOKENS_ENS,
            tokens=k in zoo.ALL_TOKEN_KINDS or k in zoo.MCK_KINDS))
    for k in evdet.KINDS:
        PROBE_KINDS.register(k, KindInfo(k, F.fit_evdet_kind, role="detector", generic=True, paired=True,
                                         mismatch=k.endswith("sel"), needs_gate=True, C=0.1,
                                         versions=evdet.KIND_VERSIONS[k]))


_register()


def layers_of(kind: str, layer: int, depth_layers: dict | None = None) -> list[int]:
    """The absolute layers a kind reads when placed at ``layer``."""

    fam = parse_kind_string(kind).family
    info = PROBE_KINDS.get(fam)
    if fam in zoo.ENS_KINDS or fam in zoo.TOKENS_ENS or not info.multi_layer:
        return zoo.kind_layers(kind, layer, depth_layers)
    layers = (depth_layers or {}).get(fam, info.layer_set)
    if not layers:
        raise ValueError(f"{fam}: a multi-layer kind needs KindInfo(layer_set=...) or depth_layers[{fam!r}]")
    return list(layers)


def parse_kind(kind: str) -> KindSpec:
    """"maxpool@24" -> KindSpec("maxpool", (24,)); "pcaressel@v2@16" -> KindSpec("pcaressel",
    (16,), 2); "linear" -> KindSpec("linear"). Raises ValueError for a malformed string or a
    version the family does not have, KeyError for an unregistered family."""

    spec = parse_kind_string(kind)
    info = PROBE_KINDS.get(spec.family)
    if spec.version is not None and spec.version not in info.versions:
        raise ValueError(f"{spec.family} has no version {spec.version} (has {info.versions})")
    return spec


def _zoo_state(st: dict):  # any pickled monitor
    return st["monitor"]


STATE_LOADERS: dict[str, Callable[[dict], object]] = {
    "concept": linear.ConceptProbeBank.from_state,
    "meta": linear.MetaDetector.from_state,
    "zoo": _zoo_state,
}

__all__ = ["PROBE_KINDS", "STATE_LOADERS", "FitRequest", "KindInfo", "KindSpec", "evdet", "layers_of", "linear", "mlp",
           "ood", "parse_kind", "parse_kind_string", "split_kind", "split_version", "zoo"]
