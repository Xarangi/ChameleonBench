"""Run directories, recording and logging (design §8): ``RunDir`` (config + manifest + sessions), ``RunRecorder``
(Env recorder: turns / text / sources / probes), ``RunCallback`` (TRL metrics + events + optional wandb mirror),
``open_run`` (reader) and the ``runs`` commands. ``RunCallback`` imports transformers, so it loads lazily."""

from __future__ import annotations

from .commands import diff, format_ls, ls, mirror, show
from .manifest import file_hash, model_hash, provenance
from .mirror import mirror_from_jsonl
from .reader import EvalRun, Run, open_run
from .recorder import RunRecorder
from .rundir import RecipeChanged, RunDir

open = open_run  # crypsis.runs.open(path)


def __getattr__(name: str):
    if name in ("RunCallback", "namespaced"):
        from . import callback

        return getattr(callback, name)
    raise AttributeError(name)


__all__ = ["RunDir", "RecipeChanged", "RunRecorder", "RunCallback", "Run", "EvalRun", "open_run", "open", "ls", "show", "diff",
           "mirror", "format_ls", "mirror_from_jsonl", "file_hash", "model_hash", "provenance", "namespaced"]
