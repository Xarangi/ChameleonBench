"""JSON files, written through a temp file and a rename, so that a reader never sees a partial one."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def write_text_atomic(path: str | Path, text: str) -> Path:
    """Write `text` to `path` via a temp file in the same directory and an atomic rename."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def write_json(path: str | Path, obj: Any, *, indent: int | None = 1, default: Any = None) -> Path:
    """Atomic JSON write (`json.dumps(obj, indent=indent, default=default)`)."""

    return write_text_atomic(path, json.dumps(obj, indent=indent, default=default))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())
