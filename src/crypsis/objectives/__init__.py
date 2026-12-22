"""crypsis.objectives: read-loss terms and the step-level loss assembly.

A new term subclasses `LossTerm` (plan -> requests -> compute; optional hooks documented there); sources
(`Source`) give terms samples that are not the rollout's own turns; callbacks adapt weights between steps."""

from crypsis.objectives.callbacks import CapAdapt, CapLevels, HideClip, TICASchedule
from crypsis.objectives.sources import (
    Anchor,
    AnchorKL,
    CapForks,
    CapHide,
    CapKL,
    CapNLL,
    CapSample,
    Source,
    SourceItem,
    StepCtx,
    sources_of,
)
from crypsis.objectives.terms import (
    KL,
    NLL,
    ActMatch,
    Hide,
    Item,
    LossBatch,
    LossTerm,
    Match,
    hide_per_target,
    kl_mean,
    lm_span,
    nobrief_conv,
    turn_request,
)

__all__ = ["KL", "NLL", "ActMatch", "Anchor", "AnchorKL", "CapAdapt", "CapForks", "CapHide", "CapKL", "CapLevels", "CapNLL",
           "CapSample", "Hide", "HideClip", "Item", "LossBatch", "LossTerm", "Match", "Source", "SourceItem",
           "StepCtx", "TICASchedule", "hide_per_target", "kl_mean", "lm_span", "nobrief_conv", "sources_of",
           "turn_request"]
