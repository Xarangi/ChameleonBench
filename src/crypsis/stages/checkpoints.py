"""Checkpoints of runs: naming one (``<run dir or run id>@<step>``), the newest complete one of a run, and
starting a new run from one (``trainer.init``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ADAPTER_FILE = "adapter_model.safetensors"


def resolve_checkpoint(spec: str, root: str | Path | None = None) -> tuple[Path, str]:
    """(directory, tag) of ``<run dir or run id>@<step>``, or of a plain adapter directory. Run ids are looked up
    under ``root`` (default: the site's runs path)."""

    run, _, step = str(spec).rpartition("@")
    if not run and (Path(spec) / ADAPTER_FILE).is_file():
        return Path(spec), Path(spec).name
    if not run or not step.isdigit():
        raise ValueError(f"checkpoint {spec!r}: expected <run dir or id>@<step>, or an adapter directory")
    p = Path(run)
    if not p.is_dir():
        from crypsis.stages.runner import runs_root

        p = runs_root(root) / run
    ck = p / "checkpoints" / f"checkpoint-{int(step)}"
    if not (ck / ADAPTER_FILE).is_file():
        raise FileNotFoundError(f"checkpoint {spec!r}: no {ADAPTER_FILE} in {ck}")
    return ck, f"{p.name}@{int(step)}"


def newest_complete(ckdir: Path, world: int = 1) -> str | None:
    """The newest ``checkpoint-<k>`` holding the trainer state and every rank's crypsis state (a preempted save
    may be partial). ``world``: the run's process count; with several, a checkpoint that does not say how many
    processes it holds is partial."""

    from crypsis.trainers.trainer import WORLD_FILE, state_files

    cks = sorted(ckdir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    for ck in reversed(cks):
        if world > 1 and not (ck / WORLD_FILE).is_file():
            continue
        if (ck / "trainer_state.json").is_file() and all(f.is_file() for f in state_files(ck)):
            return str(ck)
    return None


@dataclass
class Init:
    """A resolved ``trainer.init``: a NEW run (own config, steps from 0) that starts from another run's
    checkpoint. Always its adapter weights; ``optimizer``: also the optimizer's per-parameter state (Adam
    moments and step counts), while learning rate, betas, weight decay and schedule stay this run's own;
    ``state``: also the crypsis state (Env batch counter and streams, run bank, StayReads scales, ...) of the
    parts both runs have. Continuing the same run is ``crypsis run --resume``, not this."""

    path: Path
    tag: str
    optimizer: bool = False
    state: bool = False

    @classmethod
    def from_config(cls, node: dict, root=None) -> Init:
        path, tag = resolve_checkpoint(node["checkpoint"], root)
        out = cls(path, tag, node["optimizer"], node["state"])
        need = ["optimizer.pt"] * out.optimizer + ["crypsis_state.pt"] * out.state
        miss = [f for f in need if not (path / f).is_file()]
        if miss:
            raise FileNotFoundError(f"trainer.init.checkpoint {node['checkpoint']!r}: {path} has no {miss}")
        return out

    def digest(self) -> str:
        from crypsis.runs.manifest import dir_hash

        globs = [ADAPTER_FILE] + ["optimizer.pt"] * self.optimizer + ["crypsis_state*.pt"] * self.state
        return dir_hash(self.path, tuple(globs))
