"""Deprecated import path: `topk_kl` lives in `crypsis.models.reader`. Kept only until
``crypsis.objectives.{terms,sources}`` import it from there; then delete this module."""

from crypsis.models.reader import topk_kl

__all__ = ["topk_kl"]
