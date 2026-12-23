"""Training backends: what ``trainer.backend`` names.

A backend is a module with two functions (its own data format, RL algorithm and parallelism are its business; the
Env, the loss terms, the run directory and the recorders are crypsis'):

- ``check(built)``: raise ValueError / TypeError for settings the backend refuses (``crypsis check`` calls it);
- ``train(built, rd, session, rank, world, *, resume, stop, init)``: train ``built.model`` on ``built.env`` with
  ``built.losses`` / ``built.pg_weight``, writing checkpoints to ``<run>/checkpoints/checkpoint-<step>``
  (``adapter_model.safetensors`` + ``crypsis_state.pt``). ``resume``: continue from the newest complete one;
  ``init``: an `crypsis.stages.checkpoints.Init` to start from (None = the model as configured); ``stop``: when
  ``stop.requested`` turns True (SIGTERM), save and return at the next step end.

``trl.grpo`` is the one built-in backend. It covers every paradigm here because the paradigm is chosen by the
scenario and the objective, not by the trainer class (docs/crypsis-usage.md §2b): fixed text or sampled turns,
read losses, policy gradient, preference pairs, or any mix. Another trainer (e.g. verl, for models that need its
sharded rollouts) is a module of your own named by import path, ``trainer.backend: mylab.verl_backend``; it drives
episodes through ``env.reset`` / ``env.step`` as `crypsis.trainers.trainer.make_rollout_func` does. What a backend
usually needs: `crypsis.stages.races.bind_env` and ``run_races``, `crypsis.runs.RunRecorder` (turns, probes),
`crypsis.trainers.trainer.read_terms` (the loss terms' reads) and `crypsis.runs.RunCallback` or its own rows in
``metrics.jsonl`` plus ``rd.update(last_step=...)``. tests/lib/own_parts.py has a small one.
"""

from __future__ import annotations

import importlib
from types import ModuleType

BACKENDS = {"trl.grpo": "crypsis.trainers.trl_grpo"}


def get_backend(name: str) -> ModuleType:
    try:
        mod = importlib.import_module(BACKENDS.get(name, name))
    except ImportError as e:
        raise ValueError(f"trainer.backend {name!r}: not one of {sorted(BACKENDS)}, and importing it failed "
                         f"({e})") from e
    missing = [f for f in ("check", "train") if not callable(getattr(mod, f, None))]
    if missing:
        raise ValueError(f"trainer.backend {name!r}: module has no {' / '.join(missing)} function")
    return mod
