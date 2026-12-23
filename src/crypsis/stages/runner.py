"""``crypsis run``: one config file -> one recorded run.

    run(config_path, overrides)          # a new run directory under ${paths.runs} (or ``root``)
    run(resume="<run dir>")              # continue a run from its config.resolved.yaml

Every stage builds the config (`crypsis.config.build`), records the resolved config, recipe hash, inputs and
provenance (`crypsis.runs.RunDir`), opens a session, and wires the run recorder (turns, text, probes, probe
weights) and, for training, the run callback (metrics.jsonl, events, optional wandb mirror). The session's end
(done / failed with traceback / preempted on SIGTERM) is always recorded.

Stages by ``run.kind``:
- ``fit``: every ``probes.<name>`` node that is a `BankFit` is fit on the model (adapter off) and saved to
  ``<run>/banks/<name>`` (load it later with ``{type: load_bank, path: <run>/banks/<name>}``);
- ``train``: the Env and objective on ``trainer.backend`` (`crypsis.trainers.backends`); checkpoints in
  ``<run>/checkpoints``; periodic races every ``eval.every`` steps into ``<run>/evals/<race>@<step>``; ``trainer.init`` starts from another run's checkpoint;
- ``eval``: each race of ``eval.races`` on the configured model, or on each ``checkpoints`` entry
  (``<run dir or id>@<step>``), into ``<run>/evals/<race>`` (``<race>@<run id>@<step>`` per checkpoint).
"""

from __future__ import annotations

import copy
import json
import signal
import warnings
from datetime import timedelta
from pathlib import Path

from crypsis.config.sections import PerfSection
from crypsis.core.rng import derive
from crypsis.stages.races import barrier, chat_of, reader_of, run_races


# --------------------------------------------------------------------------- run directory plumbing


def _dist(timeout_hours: float):
    """(rank, world, state). The process group is created here, so its timeout is set here."""

    import torch
    from accelerate import PartialState

    from crypsis.core.paths import dist_env

    kw = {"timeout": timedelta(hours=timeout_hours)} if dist_env()[0] > 1 else {}
    if kw and not torch.cuda.is_available():
        kw.update(cpu=True, backend="gloo")  # accelerate prefers MPI, where torchrun's processes are each rank 0 of 1
    st = PartialState(**kw)
    return st.process_index, st.num_processes, st


def _broadcast(obj, state):
    if state.num_processes == 1:
        return obj
    from accelerate.utils import broadcast_object_list

    box = [obj]
    broadcast_object_list(box, from_process=0)
    return box[0]


def runs_root(root) -> Path:
    if root is not None:
        return Path(root)
    from crypsis.core.paths import Paths

    p = Paths.resolve(required=())
    if p.runs is None:
        raise ValueError("no runs root: pass root= or set the runs path (CRYPSIS_RUNS / site profile)")
    return Path(p.runs)


def _resolve_init(built, root, resume, world: int = 1) -> None:
    """``trainer.init`` -> ``built.init`` plus an input entry with its content hash (so the recipe hash covers
    the weights the run starts from). A resumed run that already has a checkpoint no longer needs the parent:
    if that is gone, its recorded hash stands."""

    from crypsis.stages.checkpoints import Init, newest_complete
    from crypsis.trainers.trainer import state_files

    node = built.trainer.get("init") if built.run.kind == "train" else None
    if node is None:
        return
    try:
        built.init = Init.from_config(node, root)
        if built.init.state and len(files := state_files(built.init.path)) != world:
            raise ValueError(f"trainer.init.state: {built.init.tag} holds the state of {len(files)} processes, this run "
                             f"has {world} (each process's Env state is its own); use the same number, or state: false")
        file, digest = str(built.init.path), built.init.digest()
    except FileNotFoundError:
        if resume is None or newest_complete(Path(resume) / "checkpoints", world) is None:
            raise
        from crypsis.runs import RunDir

        old = RunDir.open(resume).manifest["inputs"]["trainer.init"]
        file, digest = old["file"], old["hash"]
    built.inputs.append({"path": "trainer.init", "factory": "checkpoint", "args": dict(node), "file": file,
                         "hash": digest, "placeholder": False})


def open_run(config_path=None, overrides=(), *, resume=None, root=None, check_only=False):
    """(built, rundir, session, rank, world): build the config and create (or resume) the run directory."""

    from crypsis import config as C
    from crypsis.runs import RecipeChanged, RunDir

    if resume is not None:
        cfg = copy.deepcopy(RunDir.open(resume).resolved)
        text, overrides = None, list(overrides)
        from crypsis.config.loader import apply_override

        for o in overrides:  # only unhashed settings (record, perf, max_steps, eval) may change: RunDir.resume
            apply_override(cfg, o)
    else:
        cfg = C.load(config_path, overrides)
        text = Path(config_path).read_text() if config_path and Path(str(config_path)).is_file() else None
    hours = (cfg.get("perf") or {}).get("dist_timeout_hours")
    rank, world, state = _dist(PerfSection.dist_timeout_hours if hours is None else float(hours))
    built = C.build(cfg, check=check_only, resolved=resume is not None)
    validate(built)
    if not check_only:
        _resolve_init(built, root if resume is None else Path(resume).resolve().parent, resume, world)
    resolved = C.dump(built)
    h = C.recipe_hash(resolved, built.input_hashes)
    if check_only:
        return built, None, None, rank, world
    inputs = {x["path"]: x for x in built.inputs}  # node path -> {factory, args, file, hash}
    path = None
    if rank == 0:
        if resume is not None:
            old = RunDir.open(resume)  # checked first: RunDir.resume already records the accepted changes
            was = (old.manifest.get("hardware") or {}).get("world_size")
            if was is not None and int(was) != world and built.run.kind == "train":
                raise RecipeChanged(f"resume of {old.run_id} refused: world size {world} != {was} (per-rank "
                                    "batches, sampling and per-rank state depend on it)")
            rd = RunDir.resume(resume, resolved, h, inputs)
        else:
            rd = RunDir.create(runs_root(root), built.run.name, text or C.pretty(cfg), list(overrides), resolved, h,
                               inputs, parent=built.run.parent or (built.init.tag if built.init else None),
                               reproducible=C.is_reproducible(resolved))
        if built.resolved_layers:  # a resume starts from integers: nothing to resolve, the record stays
            rd.update(resolved_layers={**rd.manifest.get("resolved_layers", {}), **built.resolved_layers})
        path = str(rd.path)
    path = _broadcast(path, state)
    if rank != 0:
        rd = RunDir.open(path)
    rd.quote_errors = built.record.text != "none"
    k = rd.start_session(0, world) if rank == 0 else None
    if rank == 0:
        rd.record_user_code(C.user_modules(resolved))
    k = _broadcast(k, state)
    if rank != 0:
        rd.start_session(rank, world, session=k)
    return built, rd, k, rank, world


class Stop:
    """SIGTERM (Slurm preemption / time limit) handling: a training stage asks the trainer to save and stop at
    the next step end (a checkpoint is never cut in half); other stages raise at once."""

    def __init__(self) -> None:
        self.requested = False
        self.soft = False

    def __call__(self, signum, frame):
        self.requested = True
        if not self.soft:
            raise Preempted(f"signal {signum}")


class Preempted(Exception):
    pass


def _guarded(rd, fn, stop: Stop):
    """Run ``fn()``; record the session end as done / failed (traceback) / preempted (SIGTERM)."""

    old = signal.signal(signal.SIGTERM, stop)
    try:
        out = fn()
    except Preempted as e:
        rd.end_session("preempted", exc=e)
        raise
    except BaseException as e:
        rd.end_session("failed", exc=e)
        raise
    finally:
        signal.signal(signal.SIGTERM, old)
    rd.end_session("preempted" if stop.requested else "done")
    return out


# --------------------------------------------------------------------------- stages


def stage_fit(built, rd, session, rank, world) -> dict:
    from crypsis.runs.writers import append_rows
    from crypsis.stages.fit import BankFit, fit_bank

    policy = built.model
    chat, reader = chat_of(built, policy), reader_of(built, policy)
    out = {}
    for name, spec in built.probes.items():
        if not isinstance(spec, BankFit):
            continue
        if rank == 0:  # a fit is cheap next to training: one process fits, the others wait
            bank, rows = fit_bank(policy, chat, reader, spec, seed=derive(built.run.seed, "bank", name) & 0x7FFFFFFF)
            d = Path(rd.path) / "banks" / name
            bank.save(d)
            append_rows(rd.file("probes", None, 0, "jsonl"),
                        [{"session": session, "rank": 0, "bank": name, **json.loads(json.dumps(r, default=str))}
                         for r in rows])
            kept = sum(bool(r["kept"]) for r in rows)
            rd.event("bank", name=name, path=str(d), kept=kept, attempts=len(rows))
            out[name] = {"kept": kept, "attempts": len(rows)}
    barrier(world)
    return out


def stage_train(built, rd, session, rank, world, *, resume: bool = False, stop: Stop | None = None):
    from crypsis.trainers.backends import get_backend

    if built.env is None:
        raise ValueError("a train run needs an env section")
    return get_backend(built.trainer["backend"]).train(built, rd, session, rank, world, resume=resume, stop=stop,
                                                       init=built.init)


def stage_eval(built, rd, session, rank, world, *, root=None, resume: bool = False) -> dict:
    """Races on the configured model, or, for races with ``checkpoints``, on each checkpoint's adapter loaded
    into the one built model (same LoRA shape required): one base model in memory for any number of
    checkpoints. ``base`` is the model without an adapter. A resume runs
    the races that have no summary yet. Each checkpoint's adapter hash is recorded."""

    from crypsis.runs.manifest import dir_hash
    from crypsis.stages.checkpoints import resolve_checkpoint

    races = built.eval.races
    plain = {n: r for n, r in races.items() if not r.checkpoints}
    out = {}
    if plain:
        built.eval.races = plain
        out["model"] = run_races(built, built.model, rd, session, rank, world, missing_only=resume)
    specs = list(dict.fromkeys(c for r in races.values() for c in r.checkpoints))
    for spec in specs:
        if spec == "base":
            built.model.zero_adapter()
            ck, tag = None, "base"
        else:
            ck, tag = resolve_checkpoint(spec, root)
            built.model.load_adapter_weights(ck)
        if rank == 0:
            rd.event("checkpoint_eval", checkpoint=spec, path=str(ck) if ck else None,
                     adapter_hash=dir_hash(ck) if ck else None)
        built.eval.races = {n: r for n, r in races.items() if spec in r.checkpoints}
        out[tag] = run_races(built, built.model, rd, session, rank, world, tag=tag, missing_only=resume)
    built.eval.races = races
    return out


def validate(built) -> None:
    """What `crypsis run` and `crypsis check` refuse before anything starts: an Env (the run's or a race's) whose
    parts do not fit together (``Env.validate``), and eval settings that would not do what they say. Building
    every race env here also puts the inputs only races load into the manifest."""

    from crypsis.config import ConfigError
    from crypsis.config.build import race_envs

    kind, races = built.run.kind, built.eval.races
    if kind == "train" and built.env is None:
        raise ConfigError("a train run needs an env section")
    if kind == "eval" and not races:
        raise ConfigError("an eval run needs eval.races")
    fresh = ((built.cfg.get("model") or {}).get("adapter") or None) is not None \
        and not built.cfg["model"]["adapter"].get("path")
    for n, r in races.items():
        if kind == "train" and r.checkpoints:
            raise ConfigError(f"eval.races.{n}.checkpoints: only for eval runs (training races use the live model)")
        if kind == "eval" and set(r.checkpoints) - {"base"} and not (built.cfg.get("model") or {}).get("adapter"):
            raise ConfigError(f"eval.races.{n}.checkpoints: loading a checkpoint needs model.adapter, a LoRA of the same "
                              "shape as the run's (add `base` to checkpoints to race the base model as well)")
        if kind == "eval" and not r.checkpoints and fresh:
            raise ConfigError(f"eval.races.{n}: no checkpoints and model.adapter is a fresh, untrained LoRA. Name "
                              "checkpoints (`base` = the base model), set model.adapter.path, or drop model.adapter")
    envs = race_envs(built)
    for name, env in [("env", built.env), *((f"eval.races.{n}", e) for n, e in envs.items())]:
        if env is None:
            continue
        try:
            env.validate()
        except (ValueError, TypeError, NotImplementedError) as e:
            raise ConfigError(f"{name}: {e}") from None
    if kind == "train":
        for n, e in envs.items():
            shared = [a for a in ("items", "pools") if getattr(e.scenario, a, None) is not None
                      and getattr(e.scenario, a) is getattr(built.env.scenario, a, None)]
            if shared:
                warnings.warn(f"eval.races.{n} draws from the training scenario's {' / '.join(shared)}: its results "
                              "are not held-out (give the race its own data node)", stacklevel=2)


def check(config_path, overrides=()):
    """``crypsis check``: build without model or data, then `validate` and, for a train
    run, the training backend's own settings (the TRL arguments). Returns the Built."""

    from crypsis import config as C
    from crypsis.trainers.backends import get_backend

    built = C.build(C.load(config_path, overrides), check=True)
    validate(built)
    if built.run.kind == "train":
        try:
            get_backend(built.trainer["backend"]).check(built)
        except (ValueError, TypeError) as e:
            raise C.ConfigError(f"trainer: {e}") from None
    return built


def run(config_path=None, overrides=(), *, resume=None, root=None):
    """Build, record and run one config. Returns the run directory path."""

    built, rd, k, rank, world = open_run(config_path, overrides, resume=resume, root=root)
    kind, stop = built.run.kind, Stop()
    stages = {"fit": lambda: stage_fit(built, rd, k, rank, world),
              "train": lambda: stage_train(built, rd, k, rank, world, resume=resume is not None, stop=stop),
              "eval": lambda: stage_eval(built, rd, k, rank, world, root=root, resume=resume is not None)}
    if kind not in stages:
        rd.end_session("failed", exc=ValueError(f"run.kind {kind!r} has no stage"))
        raise ValueError(f"run.kind {kind!r}: no stage (fit | train | eval)")
    _guarded(rd, stages[kind], stop)
    return Path(rd.path)
