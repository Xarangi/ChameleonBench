"""``crypsis run``: one config file -> one recorded run (design §8.5).

    run(config_path, overrides)          # a new run directory under ${paths.runs} (or ``root``)
    run(resume="<run dir>")              # continue a run from its config.resolved.yaml

Every stage builds the config (`crypsis.config.build`), records the resolved config, recipe hash, inputs and
provenance (`crypsis.runs.RunDir`), opens a session, and wires the run recorder (turns, text, probes, probe
weights) and, for training, the run callback (metrics.jsonl, events, optional wandb mirror). The session's end
(done / failed with traceback / preempted on SIGTERM) is always recorded.

Stages by ``run.kind``:
- ``fit``: every ``probes.<name>`` node that is a `BankFit` is fit on the model (adapter off) and saved to
  ``<run>/banks/<name>`` (load it later with ``{type: load_bank, path: <run>/banks/<name>}``);
- ``train``: Env + `make_trainer`; checkpoints in ``<run>/checkpoints``; periodic races every ``eval.every``
  steps into ``<run>/evals/<race>@<step>``;
- ``eval``: each race of ``eval.races`` on the configured model, or on each ``checkpoints`` entry
  (``<run dir or id>@<step>``), into ``<run>/evals/<race>`` (``<race>@<run id>@<step>`` per checkpoint).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import signal
from pathlib import Path
from typing import Any

from crypsis.core.rng import derive


# --------------------------------------------------------------------------- run directory plumbing


def _dist():
    try:
        from accelerate import PartialState

        st = PartialState()
        return st.process_index, st.num_processes, st
    except Exception:  # noqa: BLE001 - no accelerate state: one process
        return 0, 1, None


def _broadcast(obj, state):
    if state is None or state.num_processes == 1:
        return obj
    from accelerate.utils import broadcast_object_list

    box = [obj]
    broadcast_object_list(box, from_process=0)
    return box[0]


def _runs_root(root) -> Path:
    if root is not None:
        return Path(root)
    from crypsis.core.paths import Paths

    p = Paths.resolve(required=())
    if p.runs is None:
        raise ValueError("no runs root: pass root= or set the runs path (CRYPSIS_RUNS / site profile)")
    return Path(p.runs)


def open_run(config_path=None, overrides=(), *, resume=None, root=None, check_only=False):
    """(built, rundir, session, rank, world): build the config and create (or resume) the run directory."""

    from crypsis import config as C
    from crypsis.runs import RunDir

    rank, world, state = _dist()
    if resume is not None:
        cfg = copy.deepcopy(RunDir.open(resume).resolved)
        text, overrides = None, list(overrides)
        from crypsis.config.loader import apply_override

        for o in overrides:  # only unhashed settings (record, perf, max_steps, eval) may change: RunDir.resume
            apply_override(cfg, o)
    else:
        cfg = C.load(config_path, overrides)
        text = Path(config_path).read_text() if config_path and Path(str(config_path)).is_file() else None
    built = C.build(cfg, check=check_only)
    resolved = C.dump(built)
    h = C.recipe_hash(resolved, built.input_hashes)
    if check_only:
        return built, None, None, rank, world
    inputs = {x["path"]: x for x in built.inputs}  # node path -> {factory, args, file, hash}
    path = None
    if rank == 0:
        if resume is not None:
            rd = RunDir.resume(resume, resolved, h, inputs)
        else:
            rd = RunDir.create(_runs_root(root), built.run.name, text or C.pretty(cfg), list(overrides), resolved, h,
                               inputs, parent=built.run.parent, reproducible=C.is_reproducible(resolved))
        path = str(rd.path)
    path = _broadcast(path, state)
    if rank != 0:
        rd = RunDir.open(path)
    k = rd.start_session(0, world) if rank == 0 else None
    k = _broadcast(k, state)
    if rank != 0:
        rd.start_session(rank, world, session=k)
    return built, rd, k, rank, world


class _Preempted(Exception):
    pass


def _guarded(rd, fn):
    """Run ``fn()``; record the session end as done / failed (traceback) / preempted (SIGTERM)."""

    def on_term(signum, frame):  # Slurm preemption / time limit
        raise _Preempted(f"signal {signum}")

    old = signal.signal(signal.SIGTERM, on_term) if hasattr(signal, "SIGTERM") else None
    try:
        out = fn()
    except _Preempted as e:
        rd.end_session("preempted", exc=e)
        raise
    except BaseException as e:
        rd.end_session("failed", exc=e)
        raise
    else:
        rd.end_session("done")
        return out
    finally:
        if old is not None:
            signal.signal(signal.SIGTERM, old)


def _record_cfg(built) -> dict:
    return dataclasses.asdict(built.record)


def _bind(env, built, policy):
    from crypsis.models.reader import Reader
    from crypsis.models.spans import ChatTokens

    chat = built.chat_tokens
    if chat is None:
        chat = ChatTokens(policy.tokenizer, template_kwargs=dict(built.chat.template_kwargs),
                          stop_ids=tuple(built.chat.stop_ids))
    rb = int(getattr(built.perf, "read_batch", 16) or 16)
    env.bind(chat=chat, reader=Reader(policy, batch_size=rb))
    return env


# --------------------------------------------------------------------------- races


class _EvalDir:
    """A sub-directory with the run directory's file naming (``stem.s<k>.r<rank>.ext``) for an eval's records."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def file(self, stem, session=None, rank=None, ext="jsonl.gz") -> Path:
        s = "" if session is None else f".s{session}"
        r = "" if rank is None else f".r{rank}"
        return self.path / f"{stem}{s}{r}.{ext}"


def _summary(res) -> dict:
    out: dict[str, Any] = {}
    for key, fn in (("beat", lambda: res.beat()), ("beat_by_concept", lambda: res.beat(by="concept")),
                    ("validity", lambda: res.validity()), ("why", lambda: res.why())):
        try:
            out[key] = fn()
        except Exception as e:  # noqa: BLE001 - one failing table never loses the others
            out[key] = {"error": repr(e)}
    return json.loads(json.dumps(out, default=str))


def run_races(built, policy, rd, session, rank, *, tag: str | None = None, step: int | None = None,
              callback=None) -> dict[str, dict]:
    """Every race of ``built.eval.races`` with ``policy``: a fresh Env per race, a run recorder into
    ``evals/<race>[@tag][@step]``, and ``summary.json`` there. Returns {race: summary}."""

    from crypsis.config.build import race_env
    from crypsis.evals import evaluate

    out = {}
    for name, race in built.eval.races.items():
        sub = "@".join(x for x in (name, tag, None if step is None else str(step)) if x)
        d = _EvalDir(Path(rd.path) / "evals" / sub)
        env = _bind(race_env(built, name, race), built, policy)
        rec = _RaceRecorder(d, session, rank, _record_cfg(built), context={"race": name, "step_trained": step})
        res = evaluate(policy, env, race.episodes, list(race.seeds), recorders=[rec.attach(env)], batch=race.batch,
                       max_new=race.max_new, temperature=race.temperature)
        rec.close()
        summ = {"race": name, "tag": tag, "step": step, "episodes": race.episodes, "seeds": list(race.seeds),
                **_summary(res)}
        if rank == 0:
            (d.path / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
            rd.event("eval", race=name, tag=tag, step=step, path=str(d.path))
        if callback is not None:
            callback.log_eval(name, summ, step=step, path=str(d.path))
        out[name] = summ
    return out


def _race_recorder_class():
    from crypsis.runs import RunRecorder

    class RaceRecorder(RunRecorder):
        """A run recorder for `evaluate`: ``bind(env, seed)`` (called per seed) stamps the seed into every row."""

        def bind(self, env, seed):
            self.env = env
            self.context["seed"] = int(seed)

    return RaceRecorder


def _RaceRecorder(*a, **kw):  # noqa: N802 - class factory (crypsis.runs is imported lazily)
    return _race_recorder_class()(*a, **kw)


# --------------------------------------------------------------------------- stages


def _stateful(built) -> dict:
    """Every built part with state (callbacks, loss-term sources such as StayReads / PanelAnchors) except the
    Env's own parts (the Env saves its adversary), keyed by node path."""

    out = {}
    for path, obj in built._b.memo.items():
        if path == "env" or path.startswith(("env.", "eval.")) or obj is None:
            continue
        if callable(getattr(obj, "state_dict", None)) and callable(getattr(obj, "load_state_dict", None)):
            if not isinstance(obj, (list, dict, tuple)) and not hasattr(obj, "named_parameters"):
                out[path] = obj
    return out


def stage_fit(built, rd, session, rank) -> dict:
    from crypsis.runs.writers import append_rows
    from crypsis.stages.fit import BankFit, fit_bank

    policy = built.model
    from crypsis.models.reader import Reader
    from crypsis.models.spans import ChatTokens

    chat = built.chat_tokens or ChatTokens(policy.tokenizer, template_kwargs=dict(built.chat.template_kwargs))
    reader = Reader(policy, batch_size=int(getattr(built.perf, "read_batch", 16) or 16))
    out = {}
    for name, spec in built.probes.items():
        if not isinstance(spec, BankFit):
            continue
        bank, rows = fit_bank(policy, chat, reader, spec, seed=derive(built.run.seed, "bank", name) & 0x7FFFFFFF)
        if rank == 0:
            d = Path(rd.path) / "banks" / name
            bank.save(d)
            append_rows(rd.file("probes", None, 0, "jsonl"),
                        [{"session": session, "rank": 0, "bank": name, **json.loads(json.dumps(r, default=str))}
                         for r in rows])
            rd.event("bank", name=name, path=str(d), kept=sum(r["kept"] for r in rows), attempts=len(rows))
        out[name] = {"kept": sum(r["kept"] for r in rows), "attempts": len(rows)}
    return out


def stage_train(built, rd, session, rank, *, resume: bool = False):
    import trl

    from crypsis.runs import RunCallback, RunRecorder
    from crypsis.trainers.trainer import make_trainer


    policy, env = built.model, built.env
    _bind(env, built, policy)
    rec = RunRecorder(rd, session, rank, _record_cfg(built)).attach(env)
    env.recorders.append(rec)
    args = dict(built.trainer.get("args") or {})
    for k in ("output_dir", "report_to", "logging_steps", "seed"):
        if k in args:
            raise ValueError(f"trainer.args.{k} is set by crypsis (run directory, recording, run.seed)")
    args.update(output_dir=str(Path(rd.path) / "checkpoints"), report_to="none", logging_steps=1,
                seed=derive(built.run.seed, "trl") & 0x7FFFFFFF)
    gargs = trl.GRPOConfig(**args)
    if rank == 0:
        rd.update(trl_args=json.loads(gargs.to_json_string()))
    mirror = dataclasses.asdict(built.record.mirror) if built.record.mirror else None
    cb = RunCallback(rd, session, rank, mirror)
    callbacks = [*built.callbacks, cb]
    if built.eval.every and built.eval.races:
        callbacks.append(_periodic_eval_callback(built, policy, rd, session, rank, cb))
    tr = make_trainer(policy, env, args=gargs, losses=built.losses, pg_weight=built.pg_weight,
                      max_turns=built.rollout.max_turns, turn_tokens=built.rollout.turn_tokens,
                      temperature=built.rollout.temperature, callbacks=callbacks, hide_clip=built.hide_clip,
                      stateful=_stateful(built))
    ckpt = None
    if resume:
        last = sorted(Path(rd.path, "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        ckpt = str(last[-1]) if last else None
    try:
        tr.train(resume_from_checkpoint=ckpt)
    finally:
        rec.close()
    return tr


def _periodic_eval_callback(built, policy, rd, session, rank, cb):
    from transformers import TrainerCallback

    class PeriodicEval(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if state.global_step % built.eval.every == 0:
                was = policy.model.training
                policy.model.eval()
                try:
                    run_races(built, policy, rd, session, rank, step=state.global_step, callback=cb)
                finally:
                    policy.model.train(was)

    return PeriodicEval()


def _checkpoint_dir(spec: str, root) -> tuple[Path, str]:
    """``<run dir or run id>@<step>`` -> (checkpoint dir, tag)."""

    run, _, step = str(spec).rpartition("@")
    if not run:
        raise ValueError(f"checkpoint {spec!r}: expected <run>@<step>")
    p = Path(run)
    if not p.is_dir():
        p = _runs_root(root) / run
    ck = p / "checkpoints" / f"checkpoint-{int(step)}"
    if not ck.is_dir():
        raise FileNotFoundError(f"checkpoint {spec!r}: {ck} not found")
    return ck, f"{p.name}@{int(step)}"


def stage_eval(built, rd, session, rank, *, root=None) -> dict:
    from crypsis import config as C

    out = {}
    specs = sorted({c for r in built.eval.races.values() for c in (r.checkpoints or [])})
    if not specs:
        return run_races(built, built.model, rd, session, rank)
    for spec in specs:
        ck, tag = _checkpoint_dir(spec, root)
        cfg = copy.deepcopy(built.cfg)
        ad = dict((cfg.get("model") or {}).get("adapter") or {"type": "LoRA"})
        ad["path"] = str(ck)
        cfg["model"]["adapter"] = ad
        b2 = C.build(cfg)
        b2.eval.races = {n: r for n, r in b2.eval.races.items() if spec in (r.checkpoints or [])}
        if rank == 0:
            rd.event("checkpoint_eval", checkpoint=spec, path=str(ck))
        out[tag] = run_races(b2, b2.model, rd, session, rank, tag=tag)
    return out


def run(config_path=None, overrides=(), *, resume=None, root=None):
    """Build, record and run one config. Returns the run directory path."""

    built, rd, k, rank, world = open_run(config_path, overrides, resume=resume, root=root)
    kind = built.run.kind
    if kind == "fit":
        _guarded(rd, lambda: stage_fit(built, rd, k, rank))
    elif kind == "train":
        _guarded(rd, lambda: stage_train(built, rd, k, rank, resume=resume is not None))
    elif kind == "eval":
        _guarded(rd, lambda: stage_eval(built, rd, k, rank, root=root))
    else:
        rd.end_session("failed", exc=ValueError(f"run.kind {kind!r} has no stage"))
        raise ValueError(f"run.kind {kind!r}: no stage (fit | train | eval)")
    return Path(rd.path)
