"""Environment variables only locate resources (design §8): every read of os.environ / os.getenv in crypsis
goes through crypsis.core.paths, so a config fully determines a run's results."""

from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "crypsis"
ALLOWED = {"core/paths.py"}


def test_only_core_paths_reads_the_environment():
    pat = re.compile(r"os\.environ|os\.getenv|getenv\(")
    bad = []
    for p in sorted(SRC.rglob("*.py")):
        rel = p.relative_to(SRC).as_posix()
        if rel in ALLOWED:
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if pat.search(line) and not line.lstrip().startswith("#"):
                bad.append(f"{rel}:{i}: {line.strip()}")
    assert not bad, "\n".join(bad)
