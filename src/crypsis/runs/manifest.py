"""Provenance for run manifests and session events: software versions, hardware, code state,
Slurm ids, and content hashes of input files and base models.

Nothing here imports the heavy packages to learn their versions (importlib.metadata only). The CUDA version is
read from torch's ``version.py`` without importing torch. Environment variables are read only for resource
information (SLURM_*, host) and are recorded, never hashed.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import importlib.util
import os
import platform
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..core.paths import launch_env

PACKAGES = ("torch", "transformers", "trl", "peft", "accelerate", "vllm", "datasets", "safetensors", "numpy",
            "omegaconf", "wandb")
SLURM_VARS = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION",
              "SLURM_CLUSTER_NAME", "SLURM_NODELIST", "SLURM_RESTART_COUNT", "SLURM_JOB_NUM_NODES", "SLURM_NTASKS",
              "SLURM_GPUS_ON_NODE", "SLURM_CPUS_PER_TASK")
WEIGHT_GLOBS = ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf", "*.json", "*.model", "*.txt")
PKG_ROOT = Path(__file__).resolve().parents[1]  # src/crypsis
REPO_ROOT = PKG_ROOT.parents[1]


def _cuda_version() -> str | None:
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return None
    vf = Path(list(spec.submodule_search_locations)[0]) / "version.py"
    m = re.search(r"^cuda\s*(?::[^=]*)?=\s*['\"]([^'\"]+)['\"]", vf.read_text(), re.M) if vf.is_file() else None
    return m.group(1) if m else None


def software() -> dict[str, Any]:
    out: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    try:
        out["cuda"] = _cuda_version()
    except OSError:
        out["cuda"] = None
    return out


def gpus() -> list[dict[str, Any]]:
    """Visible GPUs via torch.cuda (empty without torch or CUDA)."""

    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        out.append({"index": i, "name": p.name, "mem_gb": round(p.total_memory / 2**30, 1)})
    return out


def hardware(world: int | None = None) -> dict[str, Any]:
    g = gpus()
    return {"host": socket.gethostname(), "cpus": os.cpu_count(), "gpus": g, "gpu_model": g[0]["name"] if g else None,
            "gpu_count": len(g), "world_size": world,
            "cuda_visible_devices": launch_env(("CUDA_VISIBLE_DEVICES",)).get("CUDA_VISIBLE_DEVICES")}


def slurm() -> dict[str, str]:
    return {k[6:].lower(): v for k, v in launch_env(SLURM_VARS).items()}


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def git_state() -> dict[str, Any]:
    """{commit, branch, dirty, diff (text, only when dirty)}. Outside a git checkout, the commit a synced copy names in
    its COMMIT file ("<sha>" or "<sha> dirty", scripts/slurm/crypsis_sync.sh), else None."""

    commit = _git("rev-parse", "HEAD")
    if commit is None:
        f = PKG_ROOT / "COMMIT"
        sha, _, flag = f.read_text().strip().partition(" ") if f.is_file() else ("", "", "")
        return {"commit": sha or None, "branch": None, "dirty": bool(flag) if sha else None, "diff": None}
    status = _git("status", "--porcelain", "--untracked-files=no") or ""
    dirty = bool(status.strip())
    return {"commit": commit.strip(), "branch": (_git("rev-parse", "--abbrev-ref", "HEAD") or "").strip() or None,
            "dirty": dirty, "diff": (_git("diff", "HEAD") or "") if dirty else None}


_SRC_HASH: str | None = None


def src_hash(root: Path = PKG_ROOT) -> str:
    """Content hash of the package's *.py and *.yaml files (relative path + bytes), cached per process."""

    global _SRC_HASH
    if _SRC_HASH is not None and root == PKG_ROOT:
        return _SRC_HASH
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.suffix in (".py", ".yaml", ".yml") and "__pycache__" not in x.parts):
        h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes() + b"\0")
    d = h.hexdigest()
    if root == PKG_ROOT:
        _SRC_HASH = d
    return d


_FILE_CACHE: dict[tuple[str, int, int], str] = {}


def file_hash(path: str | Path) -> str:
    """sha256 of a file's bytes, cached by (resolved path, size, mtime_ns) for the process."""

    p = Path(path).resolve()
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    if key not in _FILE_CACHE:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        _FILE_CACHE[key] = h.hexdigest()
    return _FILE_CACHE[key]


def dir_hash(path: str | Path, globs: tuple[str, ...] = WEIGHT_GLOBS) -> str:
    root = Path(path)
    files = sorted({f for g in globs for f in root.rglob(g) if f.is_file()})
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(root)).encode() + b"\0" + file_hash(f).encode() + b"\0")
    return h.hexdigest()


def _hub_cached_revision(repo_id: str, revision: str | None) -> str | None:
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return None
    ref = Path(HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--")) / "refs" / (revision or "main")
    return ref.read_text().strip() if ref.is_file() else None


def model_hash(path_or_id: str | Path, revision: str | None = None) -> dict[str, Any]:
    """How a base model is identified: a hub commit sha when known (given, or resolved from the local HF cache's
    refs without network), otherwise a hash of the weight files of a local directory."""

    s = str(path_or_id)
    if revision and re.fullmatch(r"[0-9a-f]{40}", revision):
        return {"model": s, "kind": "revision", "hash": revision}
    p = Path(s)
    if p.exists():
        return {"model": s, "kind": "files", "hash": file_hash(p) if p.is_file() else dir_hash(p)}
    sha = _hub_cached_revision(s, revision)
    if sha:
        return {"model": s, "kind": "revision", "hash": sha, "ref": revision or "main"}
    return {"model": s, "kind": "unresolved", "hash": None, "ref": revision}


def input_entry(path: str | Path, expect_hash: str | None = None) -> dict[str, Any]:
    """Manifest entry for an input file or directory; raises on an ``expect_hash`` mismatch."""

    p = Path(path)
    h = file_hash(p) if p.is_file() else dir_hash(p)
    if expect_hash is not None and h != expect_hash:
        raise ValueError(f"input {p}: content hash {h} != expect_hash {expect_hash}")
    return {"path": str(p), "hash": h, "bytes": p.stat().st_size if p.is_file() else None}


def provenance(world: int | None = None) -> dict[str, Any]:
    """Everything a session-start event records (the git diff text is returned separately by the caller)."""

    return {"software": software(), "hardware": hardware(world), "slurm": slurm(), "git": git_state(),
            "src_hash": src_hash(), "argv": list(sys.argv), "pid": os.getpid()}
