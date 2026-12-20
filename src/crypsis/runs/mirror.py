"""Optional metric mirrors (design §8.4, ``record.mirror``; off by default). metrics.jsonl stays canonical; a
mirror only sends a glob-filtered subset of each row to wandb, and can be replayed later from the JSONL.

``record.mirror`` form::

    {wandb: {project: crypsis, entity: null, group: k03q, every: 1, metrics: ["loss/*", "opt/lr"],
             tags: [], mode: null, dir: null, id: null}}
"""

from __future__ import annotations

import math
import re
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

SKIP = ("step", "session", "rank", "time", "epoch")


def wanted(name: str, patterns) -> bool:
    return any(fnmatchcase(name, p) for p in (patterns or ["*"]))


class WandbMirror:
    def __init__(self, cfg: dict, run_id: str, config: dict | None = None, tags=None, dir: str | Path | None = None):
        import wandb

        self.patterns = list(cfg.get("metrics") or ["*"])
        self.every = max(1, int(cfg.get("every") or 1))
        rid = cfg.get("id") or re.sub(r"[^A-Za-z0-9_.-]", "-", run_id)[:120]
        self.run = wandb.init(project=cfg.get("project") or "crypsis", entity=cfg.get("entity"), group=cfg.get("group"),
                              name=run_id, id=rid, resume="allow", config=config or {},
                              tags=[str(t) for t in list(tags or []) + list(cfg.get("tags") or [])][:64],
                              dir=str(cfg.get("dir") or dir) if (cfg.get("dir") or dir) else None,
                              mode=cfg.get("mode"), reinit="create_new")
        self.sent = 0

    def filter(self, row: dict) -> dict:
        out = {}
        for k, v in row.items():
            if k in SKIP or not wanted(k, self.patterns):
                continue
            if isinstance(v, bool):
                v = int(v)
            if isinstance(v, (int, float)) and math.isfinite(v):
                out[k] = v
        return out

    def log(self, row: dict) -> int:
        step = row.get("step")
        if step is not None and int(step) % self.every:
            return 0
        d = self.filter(row)
        if d:
            self.run.log(d, step=int(step) if step is not None else None)
            self.sent += 1
        return len(d)

    def log_summary(self, prefix: str, summary: dict, step: int | None = None) -> None:
        flat = _flat(summary, prefix)
        d = {k: v for k, v in flat.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if d:
            self.run.log(d, step=step)

    def finish(self) -> None:
        self.run.finish()


def _flat(d: Any, prefix: str) -> dict:
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(_flat(v, f"{prefix}/{k}"))
        return out
    if isinstance(d, list) and d and all(isinstance(x, (int, float)) for x in d):  # [value, lo, hi, n] CI blocks
        return {prefix: d[0], **({f"{prefix}_lo": d[1], f"{prefix}_hi": d[2]} if len(d) >= 3 else {})}
    return {prefix: d}


def make_mirror(mirror_cfg: dict | None, rundir) -> WandbMirror | None:
    """A mirror for ``record.mirror`` (None when off). Run name = run id; config = resolved config + recipe hash;
    tags = run tags."""

    if not mirror_cfg:
        return None
    unknown = set(mirror_cfg) - {"wandb"}
    if unknown:
        raise ValueError(f"record.mirror: unsupported backends {sorted(unknown)} (only wandb)")
    cfg = mirror_cfg.get("wandb")
    if not cfg:
        return None
    m = rundir.manifest
    return WandbMirror(dict(cfg), rundir.run_id, config={**rundir.resolved, "recipe_hash": m.get("recipe_hash"),
                                                         "run_id": rundir.run_id}, tags=m.get("tags"))


def mirror_from_jsonl(rundir, cfg: dict) -> int:
    """Replay the deduplicated metrics.jsonl of a run into a mirror; returns rows sent."""

    from .reader import open_run
    from .rundir import RunDir

    rd = rundir if isinstance(rundir, RunDir) else RunDir.open(rundir)
    mir = make_mirror(cfg, rd)
    if mir is None:
        return 0
    try:
        for row in open_run(rd.path).metrics:
            mir.log(row)
    finally:
        mir.finish()
    return mir.sent
