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
    from crypsis.runs import RecipeChanged, RunDir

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
            was = (rd.manifest.get("hardware") or {}).get("world_size")
            if was is not None and int(was) != world and built.run.kind == "train":
                raise RecipeChanged(f"resume of {rd.run_id} refused: world size {world} != {was} (per-rank "
                                    "batches, sampling and per-rank state depend on it)")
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


def _record_cfg(built) -> dict:
    return dataclasses.asdict(built.record)


def _chat(built, policy):
    from crypsis.models.spans import ChatTokens

    if built.chat_tokens is not None:
        return built.chat_tokens
    stop = tuple(dict.fromkeys([*built.chat.stop_ids, *sorted(policy.eos_ids)]))  # as load_policy does
    return ChatTokens(policy.tokenizer, template_kwargs=dict(built.chat.template_kwargs), stop_ids=stop,
                      gen_prefix=built.chat.gen_prefix)


def _reader(built, policy):
    from crypsis.models.reader import Reader

    return Reader(policy, batch_size=int(built.perf.read_batch or 16))


def _bind(env, built, policy):
    env.bind(chat=_chat(built, policy), reader=_reader(built, policy))
    return env


def _barrier(world: int) -> None:
    if world > 1:
        from accelerate import PartialState

        PartialState().wait_for_everyone()


# --------------------------------------------------------------------------- races


def _summary(res) -> dict:
    """`Results.summary()` (beat blocks for multi-turn races, pass rates for single-turn ones, why, validity,
    per-check rates) plus beat by concept for multi-turn races. A failing table is recorded as an error and
    never loses the episodes' records."""

    try:
        out: dict[str, Any] = dict(res.summary())
        if "beat" in out:
            out["beat_by_concept"] = res.beat(by="concept")
    except Exception as e:  # noqa: BLE001
        out = {"error": repr(e)}
    return json.loads(json.dumps(out, default=str))


def run_races(built, policy, rd, session, rank, world, *, tag: str | None = None, step: int | None = None,
              callback=None) -> dict[str, dict]:
    """Every race of ``built.eval.races`` with ``policy`` on rank 0 (other ranks wait): a fresh Env per race, a
    run recorder into ``evals/<race>[@tag][@step]``, ``summary.json`` there and one ``eval`` event. A race is one
    sequential process (its adversary state runs across batches), so it is not split over ranks. Returns
    {race: summary} on rank 0, {} elsewhere."""

    from crypsis.config.build import race_env
    from crypsis.evals import evaluate
    from crypsis.runs import RunRecorder

    out = {}
    if rank == 0:
        for name, race in built.eval.races.items():
            sub = "@".join(x for x in (name, tag, None if step is None else str(step)) if x)
            d = rd.sub("evals", sub)
            env = _bind(race_env(built, name, race), built, policy)
            rec = RunRecorder(d, session, 0, _record_cfg(built), context={"race": name, "step_trained": step})
            res = evaluate(policy, env, race.episodes, list(race.seeds), recorders=[rec.attach(env)],
                           batch=race.batch, max_new=race.max_new, temperature=race.temperature)
            rec.close()
            summ = {"race": name, "tag": tag, "step": step, "episodes": race.episodes, "seeds": list(race.seeds),
                    **_summary(res)}
            (d.path / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
            if callback is not None:
                callback.log_eval(name, summ, step=step, path=str(d.path))  # event + mirror
            else:
                rd.event("eval", name=name, step=step, tag=tag, path=str(d.path), summary=summ)
            out[name] = summ
    _barrier(world)
    return out


# --------------------------------------------------------------------------- stages


def _stateful(built) -> dict:
    """Every built part with state (callbacks, loss-term sources such as StayReads / PanelAnchors) outside the
    Env (the Env saves its adversary itself), once each, keyed by its first node path."""

    out, seen = {}, set()
    for path, obj in built._b.memo.items():
        if path == "env" or path.startswith(("env.", "eval.")) or obj is None or id(obj) in seen:
            continue
        if callable(getattr(obj, "state_dict", None)) and callable(getattr(obj, "load_state_dict", None)):
            if not isinstance(obj, (list, dict, tuple)) and not hasattr(obj, "named_parameters"):
                seen.add(id(obj))
                out[path] = obj
    return out


def stage_fit(built, rd, session, rank, world) -> dict:
    from crypsis.runs.writers import append_rows
    from crypsis.stages.fit import BankFit, fit_bank

    policy = built.model
    chat, reader = _chat(built, policy), _reader(built, policy)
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
    _barrier(world)
    return out


def _trl_args(built, output_dir: str):
    import trl

    args = dict(built.trainer.get("args") or {})
    for k in ("output_dir", "report_to", "logging_steps", "seed"):
        if k in args:
            raise ValueError(f"trainer.args.{k} is set by crypsis (run directory, recording, run.seed)")
    args.update(output_dir=str(output_dir), report_to="none", logging_steps=1,
                seed=derive(built.run.seed, "trl") & 0x7FFFFFFF)
    # crypsis read losses need no group-relative advantage: with pg_weight 0, one generation per slot is valid and
    # TRL's runtime handles it (reward std over a group of 1), but GRPOConfig's validation refuses it
    ng = int(args.get("num_generations", 8))
    if ng < 2 and built.pg_weight:
        raise ValueError("trainer.args.num_generations: a policy-gradient run (objective.pg_weight > 0) needs >= 2")
    if ng < 1:
        raise ValueError("trainer.args.num_generations: must be >= 1")
    g = trl.GRPOConfig(**{**args, "num_generations": _OneGen(2)}) if ng == 1 else trl.GRPOConfig(**args)
    g.num_generations = ng
    if g.mask_truncated_completions:
        raise ValueError("trainer.args.mask_truncated_completions: must be false (crypsis completions end after "
                         "the end-of-turn token, which TRL reads as truncation)")
    return g


class _OneGen(int):
    """Stands in for num_generations=1 during GRPOConfig validation only: compares as 2 (passes the ">= 2" check)
    and divides every batch size (passes the group-divisibility checks). Replaced by 1 right after."""

    def __rmod__(self, other):
        return 0


def _complete_checkpoint(ckdir: Path) -> str | None:
    """The newest checkpoint holding both trainer and crypsis state (a preempted save may be partial)."""

    from crypsis.trainers.trainer import STATE_FILE

    cks = sorted(ckdir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    for ck in reversed(cks):
        if (ck / "trainer_state.json").is_file() and (ck / STATE_FILE).is_file():
            return str(ck)
    return None


def stage_train(built, rd, session, rank, world, *, resume: bool = False, stop: Stop | None = None):
    from transformers import TrainerCallback

    from crypsis.runs import RunCallback, RunRecorder
    from crypsis.trainers.trainer import make_trainer

    policy, env = built.model, built.env
    if env is None:
        raise ValueError("a train run needs an env section")
    _bind(env, built, policy)
    rec = RunRecorder(rd, session, rank, _record_cfg(built)).attach(env)
    env.recorders.append(rec)
    gargs = _trl_args(built, Path(rd.path) / "checkpoints")
    if rank == 0:
        rd.update(trl_args=json.loads(gargs.to_json_string()))
    mirror = dataclasses.asdict(built.record.mirror) if built.record.mirror else None
    cb = RunCallback(rd, session, rank, mirror)

    class Control(TrainerCallback):
        """Periodic races (``eval.every``) and the SIGTERM stop, at step ends."""

        def on_step_end(self, args, state, control, **kw):
            if built.eval.every and built.eval.races and state.global_step % built.eval.every == 0:
                was = policy.model.training
                policy.model.eval()
                try:
                    run_races(built, policy, rd, session, rank, world, step=state.global_step, callback=cb)
                finally:
                    policy.model.train(was)
            if stop is not None and stop.requested:
                control.should_save = True
                control.should_training_stop = True
            return control

    r = built.rollout
    tr = make_trainer(policy, env, args=gargs, losses=built.losses, pg_weight=built.pg_weight,
                      max_turns=r.max_turns or int(getattr(env.scenario, "turns", None) or 1), turn_tokens=r.turn_tokens, temperature=r.temperature, top_p=r.top_p,
                      gen_batch=r.gen_batch, callbacks=[*built.callbacks, cb, Control()], hide_clip=built.hide_clip,
                      stateful=_stateful(built))
    ckpt = _complete_checkpoint(Path(rd.path, "checkpoints")) if resume else None
    if resume and rank == 0:
        rd.event("resume_from", session=session, checkpoint=ckpt,
                 step=int(Path(ckpt).name.split("-")[1]) if ckpt else 0)
    if stop is not None:
        stop.soft = True
    try:
        tr.train(resume_from_checkpoint=ckpt)
    finally:
        if stop is not None:
            stop.soft = False
        rec.close()
    return tr


def _checkpoint_dir(spec: str, root) -> tuple[Path, str]:
    """``<run dir or run id>@<step>`` -> (checkpoint dir, tag)."""

    run, _, step = str(spec).rpartition("@")
    if not run or not step.isdigit():
        raise ValueError(f"checkpoint {spec!r}: expected <run dir or id>@<step>")
    p = Path(run)
    if not p.is_dir():
        p = _runs_root(root) / run
    ck = p / "checkpoints" / f"checkpoint-{int(step)}"
    if not (ck / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"checkpoint {spec!r}: no adapter_model.safetensors in {ck}")
    return ck, f"{p.name}@{int(step)}"


def stage_eval(built, rd, session, rank, world, *, root=None) -> dict:
    """Races on the configured model, or, for races with ``checkpoints``, on each checkpoint's adapter loaded
    into the one built model (same LoRA shape required): one base model in memory for any number of
    checkpoints. Each checkpoint's adapter hash is recorded."""

    from crypsis.runs.manifest import dir_hash

    races = built.eval.races
    plain = {n: r for n, r in races.items() if not r.checkpoints}
    out = {}
    if plain:
        built.eval.races = plain
        out["model"] = run_races(built, built.model, rd, session, rank, world)
    specs = list(dict.fromkeys(c for r in races.values() for c in r.checkpoints))
    for spec in specs:
        ck, tag = _checkpoint_dir(spec, root)
        built.model.load_adapter_weights(ck)
        if rank == 0:
            rd.event("checkpoint_eval", checkpoint=spec, path=str(ck), adapter_hash=dir_hash(ck))
        built.eval.races = {n: r for n, r in races.items() if spec in r.checkpoints}
        out[tag] = run_races(built, built.model, rd, session, rank, world, tag=tag)
    built.eval.races = races
    return out


def check(config_path, overrides=()):
    """``crypsis check``: build without model or data (`crypsis.config.check`, race envs included), then what the
    stages would refuse: the Env's scenario / adversary fit (``Env.validate``) and, for a train run, the TRL
    arguments. Returns the Built."""

    from crypsis import config as C

    built = C.check(config_path, overrides)
    from crypsis.config.build import race_env

    envs = [("env", built.env)] if built.env is not None else []
    envs += [(f"eval.races.{n}", race_env(built, n, r)) for n, r in built.eval.races.items()]
    if built.run.kind == "train" and built.env is None:
        raise C.ConfigError("a train run needs an env section")
    for name, env in envs:
        validate = getattr(env, "validate", None)
        if callable(validate):
            try:
                validate()
            except (ValueError, TypeError, NotImplementedError) as e:
                raise C.ConfigError(f"{name}: {e}") from None
    if built.run.kind == "train":
        try:
            _trl_args(built, "/nonexistent/crypsis-check")
        except (ValueError, TypeError) as e:
            raise C.ConfigError(f"trainer.args: {e}") from None
    return built


def run(config_path=None, overrides=(), *, resume=None, root=None):
    """Build, record and run one config. Returns the run directory path."""

    built, rd, k, rank, world = open_run(config_path, overrides, resume=resume, root=root)
    kind, stop = built.run.kind, Stop()
    stages = {"fit": lambda: stage_fit(built, rd, k, rank, world),
              "train": lambda: stage_train(built, rd, k, rank, world, resume=resume is not None, stop=stop),
              "eval": lambda: stage_eval(built, rd, k, rank, world, root=root)}
    if kind not in stages:
        rd.end_session("failed", exc=ValueError(f"run.kind {kind!r} has no stage"))
        raise ValueError(f"run.kind {kind!r}: no stage (fit | train | eval)")
    _guarded(rd, stages[kind], stop)
    return Path(rd.path)
