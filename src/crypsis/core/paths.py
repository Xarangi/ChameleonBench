# ruff: noqa: E501
"""Filesystem roots (raw cache, artifacts, HF cache, runs) without hard-coded cluster paths.

Each root is an explicit argument, else the env var CRYPSIS_RAW / CRYPSIS_ARTIFACTS / CRYPSIS_HF_CACHE /
CRYPSIS_RUNS, and otherwise is an error for required roots (no silent default). `runs` defaults to <artifacts>/runs.
Config strings use `${paths.raw}`, `${paths.artifacts}`, `${paths.hf_cache}`, `${paths.runs}`.

This module is the only place in crypsis that reads ``os.environ`` (path roots here, and the
multi-process launch variables through `dist_env`).
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ENV_VARS = {"raw_cache": "CRYPSIS_RAW", "artifacts": "CRYPSIS_ARTIFACTS",
            "hf_cache": "CRYPSIS_HF_CACHE", "runs": "CRYPSIS_RUNS"}
ALIASES = {"raw": "raw_cache", "raw_cache": "raw_cache", "artifacts": "artifacts",
           "hf_cache": "hf_cache", "hf": "hf_cache", "runs": "runs"}
_REF = re.compile(r"\$\{paths\.(\w+)\}")


class PathsError(LookupError):
    """A required root could not be resolved."""


@dataclass(frozen=True)
class Paths:
    raw_cache: Path | None = None
    artifacts: Path | None = None
    hf_cache: Path | None = None
    runs: Path | None = None

    @property
    def raw(self) -> Path | None:
        return self.raw_cache

    @classmethod
    def resolve(
        cls,
        *,
        raw_cache: str | Path | None = None,
        artifacts: str | Path | None = None,
        hf_cache: str | Path | None = None,
        runs: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        required: tuple[str, ...] = ("raw_cache", "artifacts"),
    ) -> Paths:
        """Resolve every root (explicit > env); raise PathsError naming unresolved required ones."""

        env = os.environ if env is None else env
        explicit = {"raw_cache": raw_cache, "artifacts": artifacts, "hf_cache": hf_cache,
                    "runs": runs}
        out: dict[str, Path | None] = {}
        for name in explicit:
            v = explicit[name] or env.get(ENV_VARS[name]) or None
            out[name] = Path(v).expanduser() if v else None
        if out["runs"] is None and out["artifacts"] is not None:
            out["runs"] = out["artifacts"] / "runs"
        missing = [n for n in required if out.get(ALIASES.get(n, n)) is None]
        if missing:
            hint = ", ".join(f"{n} (arg or ${ENV_VARS[ALIASES.get(n, n)]})"
                             for n in missing)
            raise PathsError(f"unresolved path roots: {hint}")
        return cls(**out)

    def get(self, name: str) -> Path:
        """Root by name or alias (raw, raw_cache, artifacts, hf_cache, runs); error if unresolved."""

        key = ALIASES.get(name)
        if key is None:
            raise KeyError(f"unknown path root {name!r}; known: {sorted(ALIASES)}")
        v = getattr(self, key)
        if v is None:
            raise PathsError(f"path root {key!r} is not set (${ENV_VARS[key]})")
        return v


def dist_env(env: Mapping[str, str] | None = None) -> tuple[int, int]:
    """(world size, local rank) of a multi-process launch (torchrun / accelerate set WORLD_SIZE and
    LOCAL_RANK); (1, 0) for a single process. The one place outside path roots that reads the environment."""

    env = os.environ if env is None else env
    return int(env.get("WORLD_SIZE") or 1), int(env.get("LOCAL_RANK") or 0)


def launch_env(names, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The given launch variables that are set (Slurm job ids, CUDA_VISIBLE_DEVICES, ...), for provenance
    records only: nothing that changes results reads them."""

    env = os.environ if env is None else env
    return {k: env[k] for k in names if k in env}
