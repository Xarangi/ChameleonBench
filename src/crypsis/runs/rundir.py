"""The run directory: one directory per run, a fixed set of append-only files, sessions per launch.

Only rank 0 writes the manifest and events. ``status`` lives in manifest.json and every manifest update is an
atomic rewrite.
"""

from __future__ import annotations

import hashlib
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from ..core.io import read_json, write_json, write_text_atomic
from . import manifest as prov
from .writers import append_rows

# resolved-config keys that may change on resume (dotted prefixes): unhashed ones, plus for a train run the step
# budget and its periodic evals (eval is part of the recipe of an eval run)
RESUME_ALLOWED = ("record", "perf", "run.tags", "run.notes")
RESUME_ALLOWED_TRAIN = ("trainer.args.max_steps", "eval")
STATUSES = ("created", "running", "done", "failed", "preempted")


class RecipeChanged(RuntimeError):
    pass


def _plain(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    """Dotted-key view of nested dicts (lists are leaves)."""

    if isinstance(d, dict) and d:
        out: dict[str, Any] = {}
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {prefix: d}


def dict_diff(a: dict, b: dict) -> dict[str, tuple[Any, Any]]:
    fa, fb = flatten(_plain(a)), flatten(_plain(b))
    missing = object()
    out = {}
    for k in sorted(set(fa) | set(fb)):
        x, y = fa.get(k, missing), fb.get(k, missing)
        if x != y:
            out[k] = (None if x is missing else x, None if y is missing else y)
    return out


def _allowed(key: str, kind: str | None = None) -> bool:
    ok = RESUME_ALLOWED + (RESUME_ALLOWED_TRAIN if kind == "train" else ())
    return any(key == p or key.startswith(p + ".") for p in ok)


def _input_fixed(key: str, kind: str | None) -> bool:
    """Whether an input's content must stay the same (a train run's races may change on resume)."""

    return not (kind == "train" and str(key).startswith("eval."))


class SubDir:
    """A directory with run-directory file naming (``<stem>.s<k>.r<rank>.<ext>``)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def file(self, stem: str, session: int | None = None, rank: int | None = None, ext: str = "jsonl.gz") -> Path:
        s = "" if session is None else f".s{session}"
        r = "" if rank is None else f".r{rank}"
        return self.path / f"{stem}{s}{r}.{ext}"


class RunDir:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.session: int | None = None
        self.rank = 0
        self.quote_errors = True  # False (record.text: none): an exception's message is not written
        self._t0: float | None = None

    # ------------------------------------------------------------------ paths
    @property
    def run_id(self) -> str:
        return self.path.name

    @property
    def checkpoints(self) -> Path:
        return self.path / "checkpoints"

    @property
    def evals(self) -> Path:
        return self.path / "evals"

    file = SubDir.file

    def sub(self, *parts: str) -> SubDir:
        """A sub-directory (e.g. ``evals/<race>@<step>``) with the same file naming, for a recorder's files."""

        return SubDir(self.path.joinpath(*parts))

    # ------------------------------------------------------------------ create / open / resume
    @classmethod
    def create(cls, root: str | Path, name: str, config_input_text: str, overrides: list[str] | tuple[str, ...],
               resolved: dict, recipe_hash: str, inputs: dict[str, Any] | None = None, parent: Any = None,
               *, reproducible: bool = True, now: datetime | None = None) -> RunDir:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        base = f"{name}-{(now or datetime.now()).strftime('%y%m%d-%H%M')}-{recipe_hash[:6]}"
        path, i = root / base, 1
        while True:
            try:
                path.mkdir()
                break
            except FileExistsError:
                i += 1
                path = root / f"{base}-{i}"
        rd = cls(path)
        write_text_atomic(path / "config.input.yaml", config_input_text)
        write_text_atomic(path / "overrides.txt", "".join(f"{o}\n" for o in overrides))
        rd._write_resolved(resolved)
        run = (resolved or {}).get("run") or {}
        write_json(path / "manifest.json", {
            "run_id": path.name, "name": name, "kind": run.get("kind"), "tags": list(run.get("tags") or []),
            "notes": run.get("notes"), "seed": run.get("seed"), "created": datetime.now().isoformat(timespec="seconds"),
            "recipe_hash": recipe_hash, "inputs": _plain(inputs or {}), "parent": _plain(parent),
            "reproducible": reproducible, "status": "created", "sessions": 0, "last_step": None,
            "last_checkpoint": None, "code": None, "software": None, "hardware": None}, default=str)
        return rd

    @classmethod
    def open(cls, path: str | Path) -> RunDir:
        p = Path(path)
        if not (p / "manifest.json").is_file():
            raise FileNotFoundError(f"not a run directory (no manifest.json): {p}")
        return cls(p)

    @classmethod
    def resume(cls, path: str | Path, resolved: dict, recipe_hash: str, inputs: dict[str, Any] | None = None) -> RunDir:
        """Reopen for a new session. Refuses any change of the resolved config outside RESUME_ALLOWED, and a
        changed recipe hash that no allowed hashed key (max_steps, eval) explains (e.g. changed input content).
        Records the accepted changes as a ``config_change`` event and rewrites config.resolved.yaml."""

        rd = cls.open(path)
        m = rd.manifest
        old = rd.resolved
        diff = dict_diff(old, resolved)
        kind = (old.get("run") or {}).get("kind")
        bad = [k for k in diff if not _allowed(k, kind)]
        if bad:
            raise RecipeChanged(f"resume of {rd.run_id} refused; changed keys: {bad}")
        if inputs is not None:
            def by_path(x):  # inputs come as {node path: entry} or as a list of entries with "path"
                if isinstance(x, dict):
                    return x
                return {e.get("path"): e for e in (x or []) if isinstance(e, dict)}

            new_in, old_in = by_path(inputs), by_path(m.get("inputs"))
            ch = {k for k in set(new_in) | set(old_in)
                  if (new_in.get(k) or {}).get("hash") != (old_in.get(k) or {}).get("hash")
                  and _input_fixed(k, kind)}
            if ch:
                raise RecipeChanged(f"resume of {rd.run_id} refused; input content changed: {sorted(ch)}")
        hashed_change = kind == "train" and any(k.startswith(RESUME_ALLOWED_TRAIN) for k in diff)
        if recipe_hash != m["recipe_hash"] and not hashed_change:
            raise RecipeChanged(f"resume of {rd.run_id} refused: recipe hash {recipe_hash[:12]} != "
                                f"{m['recipe_hash'][:12]} with no allowed key changed")
        if diff or recipe_hash != m["recipe_hash"]:
            warn = ["trainer.args.max_steps changed: LR schedules depending on it change"] \
                if "trainer.args.max_steps" in diff else []
            rd._write_resolved(resolved)
            hist = list(m.get("recipe_hash_history") or []) + [m["recipe_hash"]]
            rd.update(recipe_hash=recipe_hash, recipe_hash_history=hist)
            rd.event("config_change", session=m.get("sessions", 0),
                     changes={k: {"old": a, "new": b} for k, (a, b) in diff.items()},
                     old_hash=m["recipe_hash"], new_hash=recipe_hash, warnings=warn)
        return rd

    def _write_resolved(self, resolved: dict) -> None:
        write_text_atomic(self.path / "config.resolved.yaml",
                          yaml.safe_dump(_plain(resolved), sort_keys=False, allow_unicode=True, width=120))

    # ------------------------------------------------------------------ manifest / events
    @property
    def manifest(self) -> dict:
        return read_json(self.path / "manifest.json")

    @property
    def resolved(self) -> dict:
        return yaml.safe_load((self.path / "config.resolved.yaml").read_text()) or {}

    def update(self, **fields: Any) -> dict:
        """Atomic manifest update (rank 0 only; a no-op on other ranks)."""

        if self.rank != 0:
            return {}
        m = self.manifest
        m.update(_plain(fields))
        write_json(self.path / "manifest.json", m, default=str)
        return m

    def set_status(self, status: str, **fields: Any) -> dict:
        if status not in STATUSES:
            raise ValueError(f"status {status!r} not in {STATUSES}")
        return self.update(status=status, **fields)

    def event(self, kind: str, **data: Any) -> None:
        """Append one event row (rank 0 only)."""

        if self.rank != 0:
            return
        row = {"time": datetime.now().isoformat(timespec="seconds"), "session": self.session, "event": kind}
        row.update(data)
        append_rows(self.path / "events.jsonl", [row])

    # ------------------------------------------------------------------ sessions
    def start_session(self, rank: int = 0, world: int = 1, session: int | None = None) -> int:
        """Begin a launch. Rank 0 increments the session counter, records provenance (Slurm ids, host, GPUs,
        world size, git commit + dirty flag + code.s<k>.diff, src hash, versions) and returns k. Other ranks
        must pass the ``session`` that rank 0 returned (broadcast it) and write nothing."""

        self.rank, self._t0 = int(rank), time.time()
        if self.rank != 0:
            if session is None:
                raise ValueError("start_session on rank > 0 needs session= (broadcast from rank 0)")
            self.session = int(session)
            return self.session
        m = self.manifest
        k = int(m.get("sessions", 0)) if session is None else int(session)
        self.session = k
        p = prov.provenance(world)
        git = p.pop("git")
        diff_text = git.pop("diff")
        diff_file = None
        if diff_text:
            diff_file = f"code.s{k}.diff"
            write_text_atomic(self.path / diff_file, diff_text)
        code = {**git, "diff_file": diff_file, "src_hash": p["src_hash"]}
        prev = m.get("code") or {}
        self.update(sessions=k + 1, status="running", code=code, software=p["software"], hardware=p["hardware"])
        self.event("session_start", rank=rank, world=world, resumed=k > 0, start_step=m.get("last_step"),
                   code=code, commit_changed=bool(prev) and prev.get("commit") != code.get("commit"),
                   slurm=p["slurm"], hardware=p["hardware"], software=p["software"], argv=p["argv"], pid=p["pid"])
        return k

    def record_user_code(self, modules: dict[str, Path]) -> None:
        """Keep the components written outside crypsis: their source hashes in the manifest (and an event when they
        changed since the last session) and a copy of each file, ``user_code.s<k>.<module>.py``."""

        new = {m: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for m, f in modules.items()}
        old = self.manifest.get("user_code") or {}
        if new == old:
            return
        for m, f in modules.items():
            if old.get(m) != new[m]:
                write_text_atomic(self.path / f"user_code.s{self.session}.{m}.py", Path(f).read_text())
        self.update(user_code=new)
        if old:
            self.event("user_code_changed", old=old, new=new)

    def end_session(self, status: str = "done", exc: BaseException | None = None, **data: Any) -> None:
        """Record the end of a launch (``done`` / ``failed`` / ``preempted``); with ``exc`` the traceback. Another
        process's traceback goes to its own file, ``fail.s<k>.r<rank>.txt``: rank 0 often only sees that it is gone."""

        tb = err = None
        if exc is not None and self.quote_errors:
            err, tb = repr(exc), "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        elif exc is not None:  # record.text: none. A message may quote an answer: the type and the code lines only
            err = type(exc).__name__
            tb = "".join(traceback.format_tb(exc.__traceback__)) + f"{err}: (message left out: record.text is none)\n"
        if self.rank != 0:
            if exc is not None and status == "failed":
                write_text_atomic(self.path / f"fail.s{self.session}.r{self.rank}.txt", tb)
            return
        if exc is not None and status == "done":
            status = "failed"
        m = self.set_status(status)
        self.event("session_end" if exc is None else "session_fail", status=status, last_step=m.get("last_step"),
                   last_checkpoint=m.get("last_checkpoint"), seconds=round(time.time() - (self._t0 or time.time()), 1),
                   error=err, traceback=tb, **data)
