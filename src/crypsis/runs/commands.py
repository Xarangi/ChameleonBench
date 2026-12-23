"""The ``crypsis runs`` commands as functions: ls, show, diff, mirror. No index file: ``ls`` scans
the manifests under a root."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .reader import open_run
from .rundir import dict_diff

MANIFEST_SKIP_DIFF = ("run_id", "created", "software.platform")


def ls(root: str | Path, tag: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
    """Run summaries from the manifests directly under ``root``, newest first."""

    out = []
    for mf in Path(root).glob("*/manifest.json"):
        try:
            m = json.loads(mf.read_text())
        except (OSError, ValueError):
            continue
        if tag is not None and tag not in (m.get("tags") or []):
            continue
        if kind is not None and m.get("kind") != kind:
            continue
        out.append({"run_id": m.get("run_id", mf.parent.name), "kind": m.get("kind"), "status": m.get("status"),
                    "last_step": m.get("last_step"), "sessions": m.get("sessions"), "created": m.get("created"),
                    "tags": m.get("tags") or [], "recipe_hash": (m.get("recipe_hash") or "")[:12],
                    "path": str(mf.parent)})
    return sorted(out, key=lambda r: r["created"] or "", reverse=True)


def format_ls(rows: list[dict]) -> str:
    head = f"{'run_id':<44} {'kind':<6} {'status':<10} {'step':>6} {'sess':>4}  tags"
    lines = [head] + [f"{r['run_id']:<44} {str(r['kind']):<6} {str(r['status']):<10} {str(r['last_step']):>6} "
                      f"{str(r['sessions']):>4}  {','.join(map(str, r['tags']))}" for r in rows]
    return "\n".join(lines)


def show(path: str | Path) -> str:
    run = open_run(path)
    m = run.manifest
    code = m.get("code") or {}
    hw = m.get("hardware") or {}
    sw = m.get("software") or {}
    ev = run.events
    lines = [f"run       {m.get('run_id')}  ({m.get('kind')})",
             f"status    {m.get('status')}  last step {m.get('last_step')}  last checkpoint {m.get('last_checkpoint')}",
             f"recipe    {m.get('recipe_hash')}  reproducible {m.get('reproducible')}",
             f"seed      {m.get('seed')}  tags {m.get('tags')}  parent {m.get('parent')}",
             f"code      {code.get('commit')}  dirty {code.get('dirty')}  diff {code.get('diff_file')}  "
             f"src {str(code.get('src_hash'))[:12]}",
             f"hardware  {hw.get('host')}  {hw.get('gpu_count')} x {hw.get('gpu_model')}  world {hw.get('world_size')}",
             "software  " + " ".join(f"{k}={v}" for k, v in sw.items() if v and k != "platform"),
             f"inputs    {len(m.get('inputs') or {})}"]
    for k, v in (m.get("inputs") or {}).items():
        lines.append(f"  {k}: {v.get('path', v.get('model')) if isinstance(v, dict) else v}  "
                     f"{str(v.get('hash'))[:12] if isinstance(v, dict) else ''}")
    lines.append(f"sessions  {m.get('sessions')}")
    for e in ev:
        if e.get("event") in ("session_start", "session_end", "session_fail", "config_change"):
            extra = {"session_start": lambda: f"host {(e.get('hardware') or {}).get('host')} slurm "
                                              f"{(e.get('slurm') or {}).get('job_id')} commit "
                                              f"{str((e.get('code') or {}).get('commit'))[:10]}",
                     "session_end": lambda: f"{e.get('status')} step {e.get('last_step')}",
                     "session_fail": lambda: f"{e.get('status')} {e.get('error')}",
                     "config_change": lambda: ", ".join(e.get("changes") or {})}[e["event"]]()
            lines.append(f"  [{e.get('session')}] {e.get('time')} {e['event']}: {extra}")
    for f in sorted(run.path.glob("fail.s*.r*.txt")):
        lines.append(f"  {f.name}: {f.read_text().strip().splitlines()[-1]}")
    n_ck = len(run.checkpoints())
    lines.append(f"checkpoints {n_ck}  evals {sorted(run.evals)}")
    return "\n".join(lines)


def diff(a: str | Path, b: str | Path) -> str:
    """Resolved-config diff, then manifest diff (provenance), as readable text."""

    ra, rb = open_run(a), open_run(b)

    def block(title: str, d: dict) -> list[str]:
        if not d:
            return [f"== {title}: identical"]
        return [f"== {title}: {len(d)} difference(s)"] + [f"  {k}: {x!r} -> {y!r}" for k, (x, y) in d.items()]

    md = {k: v for k, v in dict_diff(ra.manifest, rb.manifest).items() if not k.startswith(MANIFEST_SKIP_DIFF)}
    return "\n".join([f"--- {ra.run_id}", f"+++ {rb.run_id}", *block("config", dict_diff(ra.config, rb.config)),
                      *block("manifest", md)])


def mirror(path: str | Path, cfg: dict) -> int:
    from .mirror import mirror_from_jsonl

    return mirror_from_jsonl(path, cfg)
