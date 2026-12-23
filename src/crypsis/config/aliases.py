"""The one alias table for config ``type:`` names: every name of the package's lazy export table
(``crypsis._EXPORTS``) plus the components and factories that are not exported at top level. A ``type:`` that is
not an alias is an import path (``pkg.mod.Name``), so a new component needs no registration here.
"""

from __future__ import annotations

import importlib
from typing import Any

from crypsis import _EXPORTS

_EXTRA = {
    **{n: "crypsis.objectives.terms_tica" for n in (
        "TICATargets", "TICAHide", "TICAMatch", "TICAOff", "TICAPanel", "Improve", "ViewKL", "ViewNLL", "Stay",
        "StayReads", "ActAnchor", "PanelAnchors")},
    **{n: "crypsis.objectives.callbacks" for n in ("HideClip", "CapAdapt", "CapLevels", "TICASchedule")},
    **{n: "crypsis.recipes.tica_data" for n in ("load_gsm_pool", "load_free_pool", "load_apps_tasks", "load_families")},
    **{n: "crypsis.objectives.sources" for n in ("CapForks", "CapNLL", "CapKL", "CapHide", "Anchor", "AnchorKL")},
    **{n: "crypsis.env.reward" for n in ("CorrectReward", "FormReward", "Custom")},
    **{n: "crypsis.evals.recorders" for n in ("Jsonl", "Panel", "Counterfactual")},
    **{n: "crypsis.data.factories" for n in ("load_pools", "load_texts", "load_bank", "load_requests")},
    **{n: "crypsis.models.factory" for n in ("load_policy", "LoRA")},
    "ActMatch": "crypsis.objectives.terms",
    "BankFit": "crypsis.stages.fit",
    "FitPerf": "crypsis.probes.gates",
    "Prompted": "crypsis.env.formats",
    "Preference": "crypsis.objectives.preference",
    "load_items": "crypsis.data.factories",
    "TaskCheck": "crypsis.env.judge",
    "ConceptForm": "crypsis.env.judge",
}

ALIASES: dict[str, str] = {**_EXPORTS, **_EXTRA}


class AliasError(LookupError):
    pass


def resolve(name: str) -> Any:
    """The object an alias or an import path ``pkg.mod.Name`` (or ``pkg.mod:Qual.name``) names."""

    if name in ALIASES:
        return getattr(importlib.import_module(ALIASES[name]), name)
    if ":" in name:
        mod, qual = name.split(":", 1)
    elif "." in name:
        mod, qual = name.rsplit(".", 1)
    else:
        raise AliasError(f"unknown type {name!r}: not an alias and not an import path")
    try:
        obj: Any = importlib.import_module(mod)
    except ImportError as e:
        raise AliasError(f"type {name!r}: cannot import {mod!r} ({e})") from e
    for part in qual.split("."):
        if not hasattr(obj, part):
            raise AliasError(f"type {name!r}: {mod!r} has no {qual!r}")
        obj = getattr(obj, part)
    return obj


def name_of(obj: Any) -> str:
    """The alias of a class or function if the table names this very object, else ``module.qualname``."""

    n = getattr(obj, "__name__", None)
    if n in ALIASES:
        try:
            if resolve(n) is obj:
                return n
        except Exception:  # noqa: BLE001 - an alias whose module fails to import is not this object
            pass
    q = obj.__qualname__
    return f"{obj.__module__}:{q}" if "." in q else f"{obj.__module__}.{q}"
