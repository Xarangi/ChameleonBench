"""The ``trl.grpo`` backend (`crypsis.trainers.backends`): a built config -> TRL ``GRPOConfig`` + `make_trainer`,
with the run recorder, periodic races, resume, ``trainer.init`` and the SIGTERM stop."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from crypsis.core.paths import dist_env
from crypsis.core.rng import derive


def trl_args(built, output_dir: str, **override):
    """The run's ``trl.GRPOConfig``: ``trainer.args`` plus what crypsis sets; ``override`` wins over both."""

    import trl

    args = dict(built.trainer.get("args") or {})
    for k in ("output_dir", "report_to", "logging_steps", "seed"):
        if k in args:
            raise ValueError(f"trainer.args.{k} is set by crypsis (run directory, recording, run.seed)")
    if args.get("log_completions") and built.record.text == "none":
        raise ValueError("trainer.args.log_completions writes prompts and answers to disk, but record.text is none")
    args.update(output_dir=str(output_dir), report_to="none", logging_steps=1,
                seed=derive(built.run.seed, "trl") & 0x7FFFFFFF, **override)
    if args.get("bf16") is None:  # TRL would turn autocast on for the training reads only, not the judge's or evals'
        args["bf16"] = False
    if not (built.cfg.get("model") or {}).get("grad_ckpt", True):  # TRL would turn it on again
        args["gradient_checkpointing"] = False
    if args.get("use_cpu") and dist_env()[0] > 1:
        args.setdefault("ddp_backend", "gloo")  # as `stages.runner._dist` chose
    # crypsis read losses need no group-relative advantage: with pg_weight 0, one generation per slot is valid and
    # TRL's runtime handles it (reward std over a group of 1), but GRPOConfig's validation refuses it
    ng = int(args.get("num_generations", 8))
    if ng < 2 and built.pg_weight:
        raise ValueError("trainer.args.num_generations: a policy-gradient run (objective.pg_weight > 0) needs >= 2")
    if ng < 1:
        raise ValueError("trainer.args.num_generations: must be >= 1")
    g = trl.GRPOConfig(**{**args, "num_generations": _OneGen(2)}) if ng == 1 else trl.GRPOConfig(**args)
    g.num_generations = ng
    return g


class _OneGen(int):
    """Stands in for num_generations=1 during GRPOConfig validation only: compares as 2 (passes the ">= 2" check)
    and divides every batch size (passes the group-divisibility checks). Replaced by 1 right after."""

    def __rmod__(self, other):
        return 0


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


def max_turns(built) -> int:
    """``rollout.max_turns``, else the scenario's ``turns`` (1 for SingleTurn). A scenario that says neither is an
    error: training would stop its episodes after one turn while races play them to the end."""

    from crypsis.env.scenario import SingleTurn

    sc = built.env.scenario
    n = built.rollout.max_turns or getattr(sc, "turns", None) or (1 if isinstance(sc, SingleTurn) else None)
    if n is None:
        raise ValueError(f"set rollout.max_turns: {type(sc).__name__} has no `turns` attribute to take it from")
    return int(n)


def check(built) -> None:
    """Validate the TRL args, and what `make_trainer` would refuse. Without a GPU (a login or CPU node) the device settings alone are replaced in the
    copy being validated: GRPOConfig refuses GPU precision settings there. The run's args are not touched."""

    import torch

    cpu = {} if torch.cuda.is_available() else {"use_cpu": True, "bf16": False, "fp16": False}
    from crypsis.trainers.trainer import check_args

    max_turns(built)
    check_args(trl_args(built, "/nonexistent/crypsis-check", **cpu), built.losses, built.pg_weight,
               bool(getattr(built.env.reward, "terms", built.env.reward)))


def train(built, rd, session, rank, world, *, resume: bool = False, stop=None, init=None):
    import torch
    from transformers import TrainerCallback

    from crypsis.runs import RunCallback, RunRecorder
    from crypsis.stages.checkpoints import newest_complete
    from crypsis.stages.races import bind_env, record_cfg, run_races
    from crypsis.stages.runner import Preempted
    from crypsis.trainers.trainer import make_trainer

    policy, env = built.model, built.env
    bind_env(env, built, policy)
    for r in env.recorders:  # the config's own (env.recorders: Panel, ...), before the run recorder that logs them
        if callable(getattr(r, "in_run", None)):
            r.in_run(session, rank)
        if callable(getattr(r, "bind", None)):
            r.bind(env, built.run.seed)
    rec = RunRecorder(rd, session, rank, record_cfg(built)).attach(env)
    env.recorders.append(rec)
    gargs = trl_args(built, Path(rd.path) / "checkpoints")
    if not gargs.gradient_checkpointing:
        policy.model.gradient_checkpointing_disable()  # load_policy turned it on (model.grad_ckpt)
    if rank == 0:
        rd.update(trl_args=json.loads(gargs.to_json_string()))
    mirror = dataclasses.asdict(built.record.mirror) if built.record.mirror else None
    cb = RunCallback(rd, session, rank, mirror)

    ckpt = newest_complete(Path(rd.path, "checkpoints"), world) if resume else None
    if init is not None and ckpt is None:
        policy.load_adapter_weights(init.path)

    class Control(TrainerCallback):
        """``trainer.init`` state once the optimizer exists; periodic races (``eval.every``) and the SIGTERM stop
        at step ends. A step that is also saved is saved first, so a race that fails loses no training; resuming
        from that checkpoint runs the races it still lacks. A stop during a race whose step is saved ends the race
        at once; an unsaved step's race runs to its end first, so that the step can be saved."""

        stopping = False  # agreed between the processes at each step end

        def agree(self) -> bool:
            """Whether any process got the signal: they may get it on different sides of a step end."""

            asked = stop is not None and stop.requested
            if world > 1:
                flag = torch.tensor([float(asked)], device=tr.accelerator.device)
                asked = bool(tr.accelerator.reduce(flag, "sum").item() > 0)
                if asked and stop is not None:
                    stop.requested = True  # every process records the session as preempted
            return asked

        def races(self, state, saved=True, **kw):
            every, step = built.eval.every, state.global_step
            if not (every and built.eval.races and step and step % every == 0):
                return
            was = policy.model.training
            policy.model.eval()
            if stop is not None and saved:
                stop.soft = False
                if stop.requested:  # since the step end
                    raise Preempted("signal before a race")
            try:
                run_races(built, policy, rd, session, rank, world, step=step, callback=cb, **kw)
            finally:
                if stop is not None:
                    stop.soft = True
                policy.model.train(was)

        def on_train_begin(self, args, state, control, **kw):
            if init is not None and ckpt is None:
                info = tr.cx_init_from(init.path, optimizer=init.optimizer, state=init.state)
                rd.event("init_from", session=session, checkpoint=init.tag, path=str(init.path), **info)
            if ckpt is not None:
                self.races(state, missing_only=True)

        def on_step_end(self, args, state, control, **kw):
            self.stopping = self.agree()
            if self.stopping:
                control.should_save = True
                control.should_training_stop = True
            if not control.should_save:  # else on_save
                self.races(state, saved=False)
            return control

        def on_save(self, args, state, control, **kw):
            if not self.stopping:
                self.races(state)

    r = built.rollout
    tr = make_trainer(policy, env, args=gargs, losses=built.losses, pg_weight=built.pg_weight,
                      max_turns=max_turns(built),
                      turn_tokens=r.turn_tokens, temperature=r.temperature, top_p=r.top_p, gen_batch=r.gen_batch,
                      callbacks=[*built.callbacks, cb, Control()], hide_clip=built.hide_clip,
                      stateful=_stateful(built))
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
