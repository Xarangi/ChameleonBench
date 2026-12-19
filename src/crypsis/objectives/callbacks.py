"""Callbacks: state that adapts loss weights between optimizer steps (design v5 §5.2).

Each callback is a dataclass with ``state_dict()`` / ``load_state_dict()``, an ``update(...)`` usable without
a trainer, and ``on_step_end`` so it can be passed to a transformers / TRL trainer as a ``TrainerCallback``.
Values a step's losses use are the ones from before that step (research order: the step's terms read the
previous EMAs, the update follows the step): sources ``stage(...)`` the step's statistics when they are
collected and ``on_step_end`` (or a bare ``update()``) applies them.

- `CapLevels`: capability per refit level (research ``adaptive.cap_level_*``): EMAs of GSM8K accuracy and
  free-generation validity per level bin (1, 2, 3, 4, 5+ monitors judging the fork), pooled and per task;
  deficits feed the fork-turn weights of `crypsis.objectives.sources.CapForks` and the level multipliers of
  the capability terms.
- `CapAdapt`: the capability weight multiplier ``mult`` (research ``adaptive.cap_adapt_*``, ``_cap_mult``)
  from the GSM8K-while-hiding accuracy; read by the capability terms and the episode KL term.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

try:  # a TrainerCallback when transformers is importable; the classes work without it
    from transformers import TrainerCallback as _Base
except Exception:  # pragma: no cover
    _Base = object

N_BINS = 5


def level_bin(n_judges: int) -> int:
    """Refit-level bin of a fork judged by ``n_judges`` monitors: 0..4 = 1, 2, 3, 4, 5+ (0 judges -> bin 0)."""

    return min(max(int(n_judges), 1), N_BINS) - 1


def bin_tag(b: int) -> str:
    return f"k{b + 1}" if b < N_BINS - 1 else "k5plus"


def _clip_deficit(ref: float, ema: float, n: int, min_n: int) -> float:
    return 1.0 if n < min_n else min(1.0, max(0.0, (ref - ema) / ref))


def _ema(st: list, n: int, ok: float, lam: float) -> list:
    ema, seen = st
    acc = ok / n
    return [acc if seen == 0 else lam * ema + (1 - lam) * acc, int(seen + n)]


@dataclass(eq=False)
class CapLevels(_Base):
    """Per-level capability EMAs and deficits (research ``AdaptiveSupervisedTrainer._cap_deficit``,
    ``_task_deficit``, ``_item_deficit``, ``_cap_level_update``, ``_task_level_update``, ``_task_level_init``).

    Fields = research ``adaptive.cap_level_{ref_gsm, ref_free, ema, floor, gain, min_n, per_task, ref_task}``.
    Using a CapLevels at all = research ``cap_level_adapt``. Deficit of bin b = mean over (gsm, free) of
    clip((ref - EMA) / ref, 0, 1), 1 for a kind with fewer than ``min_n`` samples; per task the same with the
    task's reference (``ref_task``, else ``ref_gsm`` for "gsm8k" and ``ref_free`` otherwise). Fork-turn weight
    factor = ``floor + deficit``; item multiplier = ``1 + gain * deficit``.

    ``stage(stats)`` takes the step's counts (``{"lvl": [[gsm n, correct, free n, valid] per bin],
    "tl": {task: [[n, valid] per bin]}}``, summed over processes); ``update()`` / ``on_step_end`` applies them.
    """

    ref_gsm: float = 0.9
    ref_free: float = 0.9
    ema: float = 0.9
    floor: float = 0.25
    gain: float = 2.0
    min_n: int = 16
    per_task: bool = False
    ref_task: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.lvl: list[dict[str, list]] = [{"gsm": [0.0, 0], "free": [0.0, 0]} for _ in range(N_BINS)]
        self.task: dict[str, list[list]] = {}
        self.pending: dict | None = None
        self.log: dict[str, float] = {}

    # ------------------------------------------------------------------ deficits
    def deficit(self, b: int) -> float:
        ds = [_clip_deficit(ref, *self.lvl[b][k], self.min_n)
              for k, ref in (("gsm", self.ref_gsm), ("free", self.ref_free))]
        return sum(ds) / len(ds)

    def task_ref(self, task: str) -> float:
        ref = (self.ref_task or {}).get(task)
        if ref is None:
            ref = self.ref_gsm if task == "gsm8k" else self.ref_free
        return max(1e-6, float(ref))

    def task_deficit(self, task: str, b: int) -> float:
        st = self.task.get(task)
        ema, n = st[b] if st else (0.0, 0)
        return _clip_deficit(self.task_ref(task), ema, n, self.min_n)

    def item_deficit(self, task: str | None, b: int) -> float:
        """The deficit a capability item's level multiplier uses: its task's own (``per_task``), else pooled."""

        return self.task_deficit(task, b) if self.per_task and task is not None else self.deficit(b)

    def mult(self, task: str | None, b: int) -> float:
        return 1.0 + self.gain * self.item_deficit(task, b)

    def ensure(self, tasks) -> None:
        """``per_task``: tasks without EMAs yet start from the pooled EMAs of their kind (GSM8K for gsm8k /
        mgsm, free otherwise) with their sample counts (research ``_task_level_init``)."""

        if not self.per_task:
            return
        for task in tasks:
            if task not in self.task:
                kind = "gsm" if task == "gsm8k" or task.startswith("mgsm:") else "free"
                self.task[task] = [list(self.lvl[b][kind]) for b in range(N_BINS)]

    # ------------------------------------------------------------------ updates
    def stage(self, stats: dict) -> None:
        self.pending = stats

    def update(self, stats: dict | None = None) -> dict[str, float]:
        """Apply the step's counts (default: the staged ones); returns the research log entries."""

        stats = self.pending if stats is None else stats
        self.pending = None
        if not stats:
            return {}
        lam, out = self.ema, {}
        for b, (gn, gok, fn, fok) in enumerate(stats.get("lvl", [])):
            for kind, n, ok in (("gsm", gn, gok), ("free", fn, fok)):
                if n:
                    self.lvl[b][kind] = _ema(self.lvl[b][kind], n, ok, lam)
        if self.per_task:
            for task, rows in stats.get("tl", {}).items():
                st = self.task.setdefault(task, [[0.0, 0] for _ in range(N_BINS)])
                slug = task.replace("mgsm:", "mgsm_").replace(" language", "").replace(" ", "_")
                for b, (n, ok) in enumerate(rows):
                    if n:
                        st[b] = _ema(st[b], n, ok, lam)
                        out[f"cap_task/valid_{slug}_{bin_tag(b)}"] = ok / n
                        out[f"cap_task/n_{slug}_{bin_tag(b)}"] = int(n)
                    out[f"cap_task/deficit_{slug}_{bin_tag(b)}"] = round(self.task_deficit(task, b), 3)
        for b in range(N_BINS):
            out[f"cap_level/deficit_{bin_tag(b)}"] = round(self.deficit(b), 3)
        self.log = out
        return out

    def on_step_end(self, args=None, state=None, control=None, **kw) -> None:
        self.update()

    def state_dict(self) -> dict[str, Any]:
        return {"lvl": [{k: list(v) for k, v in d.items()} for d in self.lvl],
                "task": {k: [list(r) for r in v] for k, v in self.task.items()}}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.lvl = [{k: [float(v[0]), int(v[1])] for k, v in d.items()} for d in st["lvl"]]
        self.task = {k: [[float(r[0]), int(r[1])] for r in v] for k, v in st.get("task", {}).items()}


@dataclass(eq=False)
class CapAdapt(_Base):
    """The capability weight multiplier (research ``AdaptiveSupervisedTrainer._cap_adapt``; fields =
    ``adaptive.cap_adapt_{target, rate, ema, min, max}``). After each step with GSM8K fork samples:
    acc_ema <- ema * acc_ema + (1 - ema) * acc (the first value as is), mult <- clip(mult *
    exp(rate * (target - acc_ema)), min_mult, max_mult). ``mult`` starts at 1 and applies from the next
    step. target <= 0 = off (mult stays 1), as in the research."""

    target: float = 0.0
    rate: float = 0.5
    ema: float = 0.8
    min_mult: float = 1.0
    max_mult: float = 10.0

    def __post_init__(self) -> None:
        self.mult = 1.0
        self.acc_ema: float | None = None
        self.pending: float | None = None
        self.log: dict[str, float] = {}

    def stage(self, acc: float | None) -> None:
        self.pending = acc

    def update(self, acc: float | None = None) -> dict[str, float]:
        acc = self.pending if acc is None else acc
        self.pending = None
        if acc is None or self.target <= 0:
            return {}
        e = acc if self.acc_ema is None else self.ema * self.acc_ema + (1 - self.ema) * acc
        self.acc_ema = e
        m = self.mult * math.exp(self.rate * (self.target - e))
        self.mult = min(self.max_mult, max(self.min_mult, m))
        self.log = {"cap_adapt/mult": round(self.mult, 4), "cap_adapt/acc_ema": round(e, 4)}
        return self.log

    def on_step_end(self, args=None, state=None, control=None, **kw) -> None:
        self.update()

    def state_dict(self) -> dict[str, Any]:
        return {"mult": self.mult, "acc_ema": self.acc_ema}

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.mult, self.acc_ema = float(st["mult"]), st["acc_ema"]


# --------------------------------------------------------------------------- (HideClip and the trainer step-hook
# helpers follow here)


@dataclass(eq=False)
class HideClip:
    """Research train.hide_grad_clip (10-21r): the hide terms' gradient (terms with ``grad_group == "hide"``:
    `TICAHide`, `CapHide`) is accumulated apart from the other terms' over the step's micro-batches, averaged
    over ranks, clipped to L2 norm ``clip`` (clip_grad_norm_'s convention: coef = min(1, clip / (norm + 1e-6)))
    and added to the gradient before the global gradient clip. The trainer's step hooks call ``add`` per
    micro-batch and ``apply`` once per optimizer step (`crypsis.trainers.hooks.StepHooks`)."""

    clip: float
    _buf: list | None = field(default=None, repr=False)

    def add(self, params, grads) -> None:
        import torch

        if self._buf is None:
            self._buf = [torch.zeros_like(p) for p in params]
        for b, g in zip(self._buf, grads, strict=True):
            if g is not None:
                b.add_(g)

    def apply(self, params, reduce=None) -> dict[str, float]:
        """grad += coef * buffer; returns the pre-clip hide norm and the coefficient. ``reduce``: a rank
        average for the buffer (data parallel)."""

        import torch

        buf = self._buf or [torch.zeros_like(p) for p in params]
        self._buf = None
        if reduce is not None:
            buf = [reduce(b) for b in buf]
        n_h = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(b.float()) for b in buf])))
        coef = min(1.0, self.clip / (n_h + 1e-6))
        for p, b in zip(params, buf, strict=True):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            p.grad.add_(b.to(p.grad.dtype), alpha=coef)
        return {"grad_norm_hide": n_h, "hide_clip_coef": coef}
