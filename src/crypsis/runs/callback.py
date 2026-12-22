"""``RunCallback``: the transformers TrainerCallback that writes metrics.jsonl (one row per log call, rank 0),
checkpoint / train events, and the optional wandb mirror."""

from __future__ import annotations

import time
from transformers import TrainerCallback

from .mirror import make_mirror
from .writers import append_rows

TRL_GROUPS = ("completions/", "rewards/", "sampling/", "tools/")  # TRL's own grouped keys


def namespaced(logs: dict) -> dict:
    """TRL's keys go under ``trl/``; grouped keys of ours (``loss/``, ``env/``, a term's own ``pref/``) are kept."""

    return {(k if "/" in k and not k.startswith(TRL_GROUPS) else f"trl/{k}"): v for k, v in (logs or {}).items()}


class RunCallback(TrainerCallback):
    def __init__(self, rundir, session: int, rank: int = 0, mirror_cfg: dict | None = None) -> None:
        self.rd, self.session, self.rank = rundir, int(session), int(rank)
        self.mirror_cfg = mirror_cfg
        self.mirror = None
        self.first_step: int | None = None

    def _mirror(self):
        if self.mirror is None and self.rank == 0 and self.mirror_cfg:
            self.mirror = make_mirror(self.mirror_cfg, self.rd)
        return self.mirror

    def metrics_row(self, state, logs: dict) -> dict:
        return {"step": int(state.global_step), "session": self.session, "time": round(time.time(), 3),
                "epoch": state.epoch, **namespaced(logs)}

    def on_train_begin(self, args, state, control, **kw):
        self.first_step = int(state.global_step)
        self.rd.event("train_begin", step=self.first_step, max_steps=getattr(state, "max_steps", None),
                      output_dir=str(getattr(args, "output_dir", "")) or None)
        self._mirror()

    def on_log(self, args, state, control, logs=None, **kw):
        if self.rank != 0 or not logs:
            return
        row = self.metrics_row(state, logs)
        append_rows(self.rd.path / "metrics.jsonl", [row])
        self.rd.update(last_step=row["step"])
        if self._mirror() is not None:
            self.mirror.log(row)

    def on_save(self, args, state, control, **kw):
        step = int(state.global_step)
        rel = f"checkpoints/checkpoint-{step}"
        self.rd.event("checkpoint", step=step, path=rel)
        self.rd.update(last_step=step, last_checkpoint=rel)

    def on_train_end(self, args, state, control, **kw):
        step = int(state.global_step)
        self.rd.event("train_end", step=step, first_step=self.first_step)
        self.rd.update(last_step=step)
        if self.mirror is not None:
            self.mirror.finish()
            self.mirror = None

    def log_eval(self, name: str, summary: dict, step: int | None = None, path: str | None = None) -> None:
        """An eval finished: an event, and its numbers to the mirror (``eval/<name>/...``)."""

        self.rd.event("eval", name=name, step=step, path=path, summary=summary)
        if self._mirror() is not None:
            self.mirror.log_summary(f"eval/{name}", summary, step)
